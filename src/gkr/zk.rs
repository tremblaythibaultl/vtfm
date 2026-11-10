//! The graph prover and verifier under masks (M11, `crate::zk`).
//!
//! The prover binds the statement as the plain prover does, counts the messages of
//! its proof by playing the verifier's walk on none (`Masks::counting`), commits to
//! its advice with one pad per message and the slack of the end, and runs the plain
//! walk on the masked transcript, which sends every message under its pad. It then
//! replays the verifier's walk on its own messages, from a copy of the transcript,
//! for the book of their relations, and proves the book (`finish`).
//!
//! The verifier's walk is the plain verifier's on forms: every message read under
//! its pad, every comparison a relation of the book, and every claim the plain
//! verifier would open, or evaluate, a relation on the value of a claim on a
//! commitment, or on a constant.

use std::collections::BTreeSet;
use std::time::Instant;

use p3_field::PrimeCharacteristicRing;

use super::cost::{Cost, CostSheet};
use super::graph::{Constraint, Edge, Graph, Id, Kind};
use super::proof::{
    Claims, Committed, Forge, Known, Masked as MaskedPart, Proof, ProofOf, Source, Statement,
    Timer, Values, advice_members, bind_statement, commit_statement, fresh_members, group_shape,
    hadamard_shape, instance_groups, named, prefix, product_shape, prove_lookups, prove_part,
    relabel_point, sources, spread, with_prefix, zero_shape,
};
use super::witness::evaluate;
use super::{GkrError, Result};
use crate::logup::instance as lookup;
use crate::pcs::{Member, Pcs, Role};
use crate::poly::{EF, F, Tensor, eq_eval};
use crate::sumcheck::tree::reduce_sum_masked;
use crate::sumcheck::{Transcript, batch, hadamard, matmul, tree, zerocheck};
use crate::zk::finish::{self, Com, EndForge, Hidden, to_base};
use crate::zk::{Book, Masked, Masks, On, SClaim, Sym};

/// The claims of the verifier's walk on every node, as `Claims` keeps them.
struct SClaims<'g> {
    graph: &'g Graph,
    by_node: Vec<Vec<SClaim>>,
    limit: Id,
}

impl<'g> SClaims<'g> {
    fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            by_node: vec![Vec::new(); graph.nodes.len()],
            limit: graph.nodes.len(),
        }
    }

    fn add(&mut self, claim: SClaim) -> Result<()> {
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

    fn extend(&mut self, claims: impl IntoIterator<Item = SClaim>) -> Result<()> {
        claims.into_iter().try_for_each(|c| self.add(c))
    }

    fn take(&mut self, id: Id) -> Vec<SClaim> {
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

fn rejected(e: String) -> GkrError {
    GkrError::Rejected(e)
}

/// The verifier's walk on forms: the lookups of all the witnesses, then the
/// constraints, the outputs and the sweep of each; returns the claims kept for the
/// openings, per witness.
fn walk<T: Transcript<F, EF>>(
    graph: &Graph,
    statements: &[Statement<'_>],
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<Vec<Vec<(Id, SClaim)>>> {
    let k = statements.len();
    let mut claims: Vec<SClaims<'_>> = statements.iter().map(|_| SClaims::new(graph)).collect();
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let sites = graph.logup.members(i).len();
        let joint = inst.repeated(k);
        let out = lookup::verify_masked(&joint, zk, t)
            .map_err(|e| named(&format!("lookup {}", inst.name()), e))?;
        for (j, site) in out.lookups.into_iter().enumerate() {
            claims[j / sites].extend(site)?;
        }
        if k == 1 {
            claims[0].add(out.multiplicity)?;
        } else {
            let shares = zk.read(t, k).map_err(rejected)?;
            let total = shares.iter().fold(Sym::default(), |a, b| a + b.clone());
            zk.book.equal(&total, &out.multiplicity.value);
            let point = &out.multiplicity.point;
            for (c, v) in claims.iter_mut().zip(shares) {
                c.add(SClaim::new(&out.multiplicity.tensor, point.clone(), v))?;
            }
        }
        let table = graph.table(inst.table().name())?;
        for (j, c) in out.table.into_iter().enumerate() {
            if let Some(id) = graph.table_param(inst.table().name(), j) {
                claims[0].add(SClaim::new(&graph.nodes[id].name, c.point, c.value))?;
            } else {
                let v = table.column_eval(j, &c.point);
                zk.book.equal(&c.value, &Sym::constant(v));
            }
        }
    }
    let mut kept = Vec::with_capacity(k);
    for ((_, outputs), c) in statements.iter().zip(claims) {
        kept.push(walk_part(graph, outputs, c, zk, t)?);
    }
    Ok(kept)
}

fn walk_part<T: Transcript<F, EF>>(
    graph: &Graph,
    outputs: &Values,
    mut claims: SClaims<'_>,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<Vec<(Id, SClaim)>> {
    for c in &graph.constraints {
        match c {
            Constraint::ZeroCheck {
                name,
                layout,
                terms,
                ..
            } => {
                let shape = zero_shape(graph, layout, terms)?;
                let out = zerocheck::verify_masked(&shape, zk, t)
                    .map_err(|e| named(&format!("zero-check {name}"), e))?;
                claims.extend(out)?;
            }
            Constraint::ProductZero {
                name, leaves, axis, ..
            } => {
                let shape = product_shape(graph, *leaves, axis)?;
                let vars = graph.nodes[*leaves].layout.num_variables() - shape.depth();
                let point = t.sample_exts(vars);
                let root = SClaim::new(&shape.name(shape.depth()), point, Sym::default());
                let leaf = tree::verify_masked(&shape, &root, zk, t)
                    .map_err(|e| named(&format!("product {name}"), e))?;
                claims.add(leaf)?;
            }
        }
    }
    for &o in &graph.outputs {
        let n = &graph.nodes[o];
        let point = t.sample_exts(n.layout.num_variables());
        let value = outputs[&n.name].eval(&point);
        claims.add(SClaim::new(&n.name, point, Sym::constant(value)))?;
    }
    let mut kept: Vec<(Id, SClaim)> = Vec::new();
    for i in (0..graph.nodes.len()).rev() {
        let n = &graph.nodes[i];
        let mut cs = claims.take(i);
        if cs.is_empty() {
            continue;
        }
        if matches!(n.kind, Kind::Mask) {
            for c in &cs {
                let v: EF = n.layout.mask_eval(&c.point);
                zk.book.equal(&c.value, &Sym::constant(v));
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
            batch::verify_masked(n.layout.num_variables(), &n.name, &cs, zk, t)?
        };
        if n.kind.is_committed() {
            kept.push((i, claim.clone()));
        }
        let Kind::Derived { edge, .. } = &n.kind else {
            continue;
        };
        match edge {
            Edge::Linear { terms, constants } => {
                let vs = zk.read(t, terms.len()).map_err(rejected)?;
                let mut sum = Sym::default();
                for (term, v) in terms.iter().zip(&vs) {
                    let axes: Vec<&str> = term.factor.iter().map(String::as_str).collect();
                    let at: Vec<(&str, usize)> =
                        term.at.iter().map(|(a, j)| (a.as_str(), *j)).collect();
                    let w = EF::from(term.coeff)
                        * n.layout.mask_eval_axes::<EF>(&axes, &claim.point)?
                        * n.layout.index_eval_axes::<EF>(&at, &claim.point)?;
                    sum = sum + v.scale(w);
                }
                for (c, axes) in constants {
                    let axes: Vec<&str> = axes.iter().map(String::as_str).collect();
                    sum = sum + n.layout.mask_eval_axes::<EF>(&axes, &claim.point)? * EF::from(*c);
                }
                zk.book.equal(&sum, &claim.value);
                for (term, v) in terms.iter().zip(vs) {
                    let tn = &graph.nodes[term.tensor];
                    let point = n.layout.sub_point(&tn.layout, &claim.point)?;
                    claims.add(SClaim::new(&tn.name, point, v))?;
                }
            }
            Edge::Hadamard { a, b } => {
                let shape = hadamard_shape(graph, n, *a, *b)?;
                claims.extend(hadamard::verify_masked(&shape, &claim, zk, t)?)?;
            }
            Edge::Matmul {
                a,
                shape,
                a_op,
                b_op,
                ..
            } => match instance_groups(graph, *a, a_op) {
                None => {
                    claims.extend(matmul::verify_masked(shape, &claim, zk, t)?)?;
                }
                Some(groups) => {
                    let log = graph.nodes[*a].layout.axes()[0].log;
                    let values = zk.read(t, groups.len()).map_err(rejected)?;
                    let mut sum = Sym::default();
                    for (&(start, k), v) in groups.iter().zip(&values) {
                        let pre = prefix(start, k, log);
                        sum = sum + v.scale(eq_eval(&pre, &claim.point[..log - k]));
                    }
                    zk.book.equal(&sum, &claim.value);
                    for (j, (&(start, k), v)) in groups.iter().zip(values).enumerate() {
                        let gs = group_shape(graph, n, edge, k)?;
                        let gc = SClaim::new(
                            &format!("{}#{j}", n.name),
                            claim.point[log - k..].to_vec(),
                            v,
                        );
                        let [ca, cb] = matmul::verify_masked(&gs, &gc, zk, t)?;
                        let pre = prefix(start, k, log);
                        claims.add(SClaim::new(
                            &ca.tensor,
                            with_prefix(a_op, &pre, ca.point),
                            ca.value,
                        ))?;
                        claims.add(SClaim::new(
                            &cb.tensor,
                            with_prefix(b_op, &pre, cb.point),
                            cb.value,
                        ))?;
                    }
                }
            },
            Edge::Sum { input, axis } => {
                let tn = &graph.nodes[*input];
                claims.add(reduce_sum_masked(&tn.layout, axis, &tn.name, &claim)?)?;
            }
            Edge::Relabel { input, vars, fixed } => {
                let tn = &graph.nodes[*input];
                let point = relabel_point(tn.layout.num_variables(), vars, fixed, &claim.point);
                claims.add(SClaim::new(&tn.name, point, claim.value.clone()))?;
            }
        }
    }
    claims.check_empty()?;
    Ok(kept)
}

/// The relations of the kept claims: the value of a claim on a commitment, or the
/// public value at its point; and every committed tensor reached.
fn openings(
    graph: &Graph,
    source: &[Option<Source>],
    statements: &[Statement<'_>],
    advice: &[Id],
    kept: &[Vec<(Id, SClaim)>],
    book: &mut Book,
) -> Result<()> {
    for (q, part) in kept.iter().enumerate() {
        for (i, claim) in part {
            let n = &graph.nodes[*i];
            match source[*i] {
                Some(Source::Member(g, j)) => {
                    let v = book.open(On::Group(g, j), claim.point.clone());
                    book.equal(&v, &claim.value);
                }
                Some(Source::Value) => {
                    let v = statements[q].0[&n.name].eval(&claim.point);
                    book.equal(&claim.value, &Sym::constant(v));
                }
                None => {
                    let j = advice
                        .binary_search(i)
                        .map_err(|_| GkrError::Rejected(format!("a kept claim on {}", n.name)))?;
                    let v = book.open(On::Advice(q * advice.len() + j), claim.point.clone());
                    book.equal(&v, &claim.value);
                }
            }
        }
    }
    let shared: BTreeSet<Id> = kept.iter().flatten().map(|(i, _)| *i).collect();
    for part in kept {
        let opened: BTreeSet<Id> = part.iter().map(|(i, _)| *i).collect();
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

/// `prove_bound` under masks.
pub(super) fn prove_masked<P, T>(
    graph: &Graph,
    pcs: &P,
    witnesses: &[&super::witness::Witness],
    known: &[&Known<P>],
    values: &[&str],
    forge: Forge<'_>,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_end_forged(
        graph,
        pcs,
        witnesses,
        known,
        values,
        forge,
        EndForge::honest(),
        t,
    )
}

/// `prove_masked` by a prover which forges its end as `end` says.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_end_forged<P, T>(
    graph: &Graph,
    pcs: &P,
    witnesses: &[&super::witness::Witness],
    known: &[&Known<P>],
    values: &[&str],
    forge: Forge<'_>,
    end_forge: EndForge,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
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

    // The statement, as the plain prover binds it.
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
        let tensors: Vec<(&str, &Tensor<F>)> = fresh
            .iter()
            .map(|&i| (graph.nodes[i].name.as_str(), &values_of[0][i]))
            .collect();
        Some(commit_statement(pcs, &tensors)?)
    };
    let mut groups: Vec<&Committed<P::Commitment>> = known_c.clone();
    let mut datas: Vec<&P::ProverData> = known.iter().map(|k| &k.data).collect();
    if let Some(k) = &fresh_group {
        groups.push(&k.committed);
        datas.push(&k.data);
    }
    let mut statements: Vec<(Values, Values)> = Vec::with_capacity(witnesses.len());
    for (q, vs) in values_of.iter().enumerate() {
        let public_values: Values = match forge.bound {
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
        let outputs: Values = graph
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
    let refs: Vec<Statement<'_>> = statements.iter().map(|(v, o)| (v, o)).collect();
    bind_statement(graph, pcs, &groups, &refs, t)?;

    // The plan: the messages, counted on the verifier's walk.
    let mut counter = Masks::counting();
    walk(
        graph,
        &refs,
        &mut counter,
        &mut pcs.transcript(b"zktfm masked plan"),
    )?;
    let messages = counter.messages();

    // The advice with the pads and the masks of the hidden sums of the end.
    let s = Instant::now();
    let advice: Vec<Id> = (0..graph.nodes.len())
        .filter(|&i| graph.nodes[i].kind.is_advice())
        .collect();
    let group_layouts: Vec<(Vec<Member>, Role)> = groups
        .iter()
        .map(|g| (g.member_layouts(), Role::Published))
        .collect();
    let group_refs: Vec<(&[Member], Role)> =
        group_layouts.iter().map(|(m, r)| (&m[..], *r)).collect();
    let mut advice_members = advice_members(graph, &advice, witnesses.len());
    let (hidden_member, splits, masks_at) =
        finish::hidden_member(pcs, &group_refs, &advice_members, messages, &counter.book)
            .map_err(GkrError::Graph)?;
    // The pads, the masks and the slack, uniform; or for a test's control zero, so
    // that the transcript is the same in every proof of a witness.
    let mut values = crate::zk::random_exts(hidden_member.layout.len() / 2);
    if end_forge.zero_pads() {
        values.iter_mut().for_each(|p| *p = EF::ZERO);
    }
    if end_forge.reuse_pads() {
        let first = values[0];
        values[..masks_at].iter_mut().for_each(|p| *p = first);
    }
    let hidden_tensor = Tensor::new(hidden_member.layout.clone(), to_base(&values))?;
    let mut tensors: Vec<(&Tensor<F>, bool)> = values_of
        .iter()
        .flat_map(|vs| {
            advice
                .iter()
                .map(move |&i| (&vs[i], graph.nodes[i].kind.zero_padded()))
        })
        .collect();
    tensors.push((&hidden_tensor, true));
    let (c, d) = pcs.masked_commit(&tensors, Role::Fresh, None)?;
    pcs.observe(&c, t);
    spread(
        &mut timer,
        graph,
        &advice,
        "commit",
        s.elapsed().as_secs_f64(),
        true,
    );
    let mut replay = t.fork().ok_or_else(|| {
        GkrError::Graph("a masked proof on a transcript which cannot be copied".into())
    })?;

    // The walk under masks.
    let (sent, pows) = {
        let mut m = Masked::new(t, &values[..masks_at]);
        let mut claims: Vec<Claims<'_>> = values_of.iter().map(|_| Claims::new(graph)).collect();
        let mut steps = Vec::new();
        prove_lookups(
            graph,
            &values_of,
            &mut claims,
            forge.shift,
            &mut steps,
            &mut timer,
            &mut m,
        )?;
        for (vs, c) in values_of.iter().zip(claims) {
            prove_part(graph, vs, c, &mut steps, &mut timer, &mut m)?;
        }
        (m.sent, m.pows)
    };
    if sent.len() != messages {
        return Err(GkrError::Graph(format!(
            "the plan counted {messages} messages, the proof sent {}",
            sent.len()
        )));
    }

    // The book, from the prover's own messages, and its proof.
    let s = Instant::now();
    let mut zk = Masks::reading(&sent, &pows);
    let kept = walk(graph, &refs, &mut zk, &mut replay)?;
    openings(graph, &source, &refs, &advice, &kept, &mut zk.book)?;
    let at = advice_members.len();
    advice_members.push(hidden_member);
    let mut coms: Vec<Com<'_, P>> = groups
        .iter()
        .zip(&datas)
        .map(|(g, d)| Com {
            commitment: &g.commitment,
            members: g.member_layouts(),
            role: Role::Published,
            data: Some(*d),
        })
        .collect();
    coms.push(Com {
        commitment: &c,
        members: advice_members,
        role: Role::Fresh,
        data: Some(&d),
    });
    let hidden = Hidden {
        com: coms.len() - 1,
        member: at,
        messages,
        splits,
        masks_at,
        pad_values: Some(&values[..masks_at]),
        mask_values: Some(&values[masks_at..]),
    };
    let end = finish::prove_forged(pcs, &coms, &hidden, &zk.book, end_forge, t)
        .map_err(GkrError::Graph)?;
    timer.sheet.add(
        "proof: masks",
        "end",
        "open",
        &Cost::time(s.elapsed().as_secs_f64()),
    );
    let proof = Proof {
        advice: Some(c),
        steps: Vec::new(),
        openings: Vec::new(),
        zk: Some(MaskedPart {
            messages: sent,
            pows,
            finish: end,
        }),
    };
    Ok((proof, sheet))
}

/// `verify_batch` under masks.
pub(super) fn verify_masked<P, T>(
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
    let groups: Vec<&Committed<P::Commitment>> = groups.iter().collect();
    let mut source = Vec::new();
    for (values, _) in statements {
        source = sources(graph, &groups, values)?;
    }
    bind_statement(graph, pcs, &groups, statements, t)?;
    let (Some(c), Some(z)) = (&proof.advice, &proof.zk) else {
        return Err(GkrError::Rejected(
            "a masked proof without its advice or its masked messages".into(),
        ));
    };
    if !proof.steps.is_empty() || !proof.openings.is_empty() {
        return Err(GkrError::Rejected(
            "a masked proof with the steps of a plain one".into(),
        ));
    }
    pcs.observe(c, t);
    let advice: Vec<Id> = (0..graph.nodes.len())
        .filter(|&i| graph.nodes[i].kind.is_advice())
        .collect();
    let mut zk = Masks::reading(&z.messages, &z.pows);
    let kept = walk(graph, statements, &mut zk, t)?;
    if !zk.done() {
        return Err(GkrError::Rejected(
            "the proof has messages left after its walk".into(),
        ));
    }
    openings(graph, &source, statements, &advice, &kept, &mut zk.book)?;
    let mut advice_members = advice_members(graph, &advice, statements.len());
    let group_layouts: Vec<(Vec<Member>, Role)> = groups
        .iter()
        .map(|g| (g.member_layouts(), Role::Published))
        .collect();
    let group_refs: Vec<(&[Member], Role)> =
        group_layouts.iter().map(|(m, r)| (&m[..], *r)).collect();
    let (hidden_member, splits, masks_at) = finish::hidden_member(
        pcs,
        &group_refs,
        &advice_members,
        z.messages.len(),
        &zk.book,
    )
    .map_err(rejected)?;
    let at = advice_members.len();
    advice_members.push(hidden_member);
    let mut coms: Vec<Com<'_, P>> = groups
        .iter()
        .map(|g| Com {
            commitment: &g.commitment,
            members: g.member_layouts(),
            role: Role::Published,
            data: None,
        })
        .collect();
    coms.push(Com {
        commitment: c,
        members: advice_members,
        role: Role::Fresh,
        data: None,
    });
    let hidden = Hidden {
        com: coms.len() - 1,
        member: at,
        messages: z.messages.len(),
        splits,
        masks_at,
        pad_values: None,
        mask_values: None,
    };
    finish::verify(pcs, &coms, &hidden, &zk.book, &z.finish, t)
        .map_err(|e| GkrError::Rejected(format!("the masked proof: {e}")))
}

#[cfg(test)]
mod tests {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::gkr::graph::{Builder, CommitPolicy, term};
    use crate::gkr::witness::{Witness, complete};
    use crate::gkr::{prove, statement, verify};
    use crate::logup::Grouping;
    use crate::pcs::MaskedTrivial;
    use crate::poly::{Layout, embed};
    use crate::sumcheck::matmul::Operand;
    use crate::sumcheck::new_transcript;

    fn random(layout: &Layout, rng: &mut SmallRng, bound: i64) -> Tensor<F> {
        let n: usize = layout.real_sizes().iter().product();
        let v: Vec<F> = (0..n)
            .map(|_| embed(rng.random_range(-bound..bound)))
            .collect();
        Tensor::from_values(layout.clone(), &v).unwrap()
    }

    fn run(graph: &Graph, witness: &Witness) -> Result<()> {
        let pcs = MaskedTrivial;
        let public = statement(graph, &pcs, witness)?;
        let mut tp = new_transcript(b"gkr-masked");
        let (proof, _) = prove(graph, &pcs, witness, &mut tp)?;
        assert!(proof.zk.is_some() && proof.steps.is_empty());
        let mut tv = new_transcript(b"gkr-masked");
        verify(graph, &pcs, &public, &proof, &mut tv)?;
        assert_eq!(
            Transcript::<F, EF>::sample_ext(&mut tp),
            Transcript::<F, EF>::sample_ext(&mut tv)
        );
        Ok(())
    }

    /// The graph of three consumers under the hiding WHIR with masks: the published
    /// commitment of the statement in its rotated layout, the advice and pads, and the
    /// masks, each opened at one point.
    #[test]
    #[ignore]
    fn masked_under_hiding_whir() {
        let mut rng = SmallRng::seed_from_u64(64);
        let layout = Layout::new(&[("t", 3), ("e", 5)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "consumers");
        let x = b.input("x", &layout).unwrap();
        let sq = b.hadamard("sq", x, x, "activation").unwrap();
        let (q, _) = b.rescale("q", sq, 4).unwrap();
        b.range_check(q, 20, true).unwrap();
        let y = b.combine("y", &[(q, F::ONE)], "activation").unwrap();
        b.output(y);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let xi: Vec<i64> = (0..15).map(|_| rng.random_range(-1000..1000)).collect();
        let to = |v: &[i64]| {
            let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
            Tensor::from_values(layout.clone(), &f).unwrap()
        };
        let mut w = Witness::default();
        w.insert("x", to(&xi));
        let sq: Vec<i64> = xi.iter().map(|&a| a * a).collect();
        w.insert("q.rem", to(&sq.iter().map(|&a| a & 15).collect::<Vec<_>>()));
        w.insert("q", to(&sq.iter().map(|&a| a >> 4).collect::<Vec<_>>()));
        let full = complete(&graph, &w, &mut CostSheet::default()).unwrap();
        run(&graph, &full).unwrap();
        let pcs = crate::pcs::ZkWhirPcs::new(Default::default(), [7; 32]).with_masks(4);
        let public = statement(&graph, &pcs, &full).unwrap();
        let (proof, _) = prove(&graph, &pcs, &full, &mut new_transcript(b"h")).unwrap();
        verify(&graph, &pcs, &public, &proof, &mut new_transcript(b"h")).unwrap();
        let mut bad = proof.clone();
        bad.zk.as_mut().unwrap().finish.messages[5] += EF::ONE;
        assert!(verify(&graph, &pcs, &public, &bad, &mut new_transcript(b"h")).is_err());
        // A wrong witness: the relations do not hold, and the proof is refused.
        let other = full.mutated("q.rem", 2, F::ONE).unwrap();
        let (proof, _) = prove(&graph, &pcs, &other, &mut new_transcript(b"h")).unwrap();
        assert!(verify(&graph, &pcs, &public, &proof, &mut new_transcript(b"h")).is_err());
    }

    /// Forgeries of the end, each by an otherwise honest prover: a sum of the masks
    /// other than theirs, rounds on masks other than the committed ones, and a share
    /// of the linear relation other than its stack's. Each is refused.
    #[test]
    fn forged_ends_are_refused() {
        let mut rng = SmallRng::seed_from_u64(65);
        let layout = Layout::new(&[("t", 3), ("e", 5)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "forgeries");
        let x = b.input("x", &layout).unwrap();
        let sq = b.hadamard("sq", x, x, "activation").unwrap();
        let y = b.combine("y", &[(sq, F::TWO)], "activation").unwrap();
        b.output(y);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let mut w = Witness::default();
        w.insert("x", random(&layout, &mut rng, 1000));
        {
            // WHIR at a lower target and grinding, so that the four proofs are cheap
            // in a debug build; the forgeries of the end do not depend on them.
            let light = crate::pcs::WhirParams {
                security_level: 40,
                pow_bits: 4,
                ..Default::default()
            };
            let pcs = &crate::pcs::ZkWhirPcs::new(light, [8; 32]).with_masks(2);
            let public = statement(&graph, pcs, &w).unwrap();
            let end = |forge: EndForge| {
                let (proof, _) = prove_end_forged(
                    &graph,
                    pcs,
                    &[&w],
                    &[],
                    &[],
                    super::super::proof::HONEST,
                    forge,
                    &mut new_transcript(b"f"),
                )
                .unwrap();
                verify(&graph, pcs, &public, &proof, &mut new_transcript(b"f"))
            };
            end(EndForge::default()).unwrap();
            let refused = |r: Result<()>| matches!(r, Err(GkrError::Rejected(_)));
            assert!(refused(end(EndForge {
                mask_sum: EF::ONE,
                ..EndForge::default()
            })));
            assert!(refused(end(EndForge {
                other_masks: true,
                ..EndForge::default()
            })));
            assert!(refused(end(EndForge {
                share: EF::ONE,
                ..EndForge::default()
            })));
        }
    }

    /// The messages of masked proofs of two witnesses with the same public data, a
    /// row sum of the squares of two inputs which differ but by a swap in a row: over
    /// many proofs each message is uniform, and alike for both witnesses, in the top
    /// bits of its first coordinate, by chi-square tests at a level of about 10^-7;
    /// the plain proof's messages, the same in every proof of a witness, fail them.
    #[test]
    #[ignore]
    fn masked_messages_are_uniform() {
        use p3_field::{BasedVectorSpace, PrimeField64};
        let layout = Layout::new(&[("t", 3), ("e", 4)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "uniform");
        let x = b.input("x", &layout).unwrap();
        let sq = b.hadamard("sq", x, x, "activation").unwrap();
        let y = b.sum("y", sq, "e", "activation").unwrap();
        b.output(y);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let values: Vec<i64> = vec![3, -7, 11, 2, 5, 8, -1, 4, 9, -6, 0, 13];
        let mut swapped = values.clone();
        swapped.swap(0, 2);
        let tensor = |v: &[i64]| {
            let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
            Tensor::from_values(layout.clone(), &f).unwrap()
        };
        let witnesses: Vec<Witness> = [values, swapped]
            .iter()
            .map(|v| {
                let mut w = Witness::default();
                w.insert("x", tensor(v));
                w
            })
            .collect();
        let pcs = MaskedTrivial;
        let outputs: Vec<_> = witnesses
            .iter()
            .map(|w| statement(&graph, &pcs, w).unwrap().outputs)
            .collect();
        assert_eq!(outputs[0], outputs[1]);
        const RUNS: usize = 256;
        const BUCKETS: usize = 16;
        let bucket = |x: EF| {
            let c: &[F] = BasedVectorSpace::<F>::as_basis_coefficients_slice(&x);
            (c[0].as_canonical_u64() >> 60) as usize
        };
        let messages = |w: &Witness| -> Vec<Vec<EF>> {
            (0..RUNS)
                .map(|_| {
                    let (proof, _) = prove(&graph, &pcs, w, &mut new_transcript(b"u")).unwrap();
                    let z = proof.zk.unwrap();
                    [z.messages, z.finish.messages].concat()
                })
                .collect()
        };
        let chi_uniform = |counts: &[usize]| -> f64 {
            let e = counts.iter().sum::<usize>() as f64 / BUCKETS as f64;
            counts.iter().map(|&c| (c as f64 - e).powi(2) / e).sum()
        };
        let chi_two = |a: &[usize], b: &[usize]| -> f64 {
            a.iter()
                .zip(b)
                .filter(|(x, y)| **x + **y > 0)
                .map(|(&x, &y)| (x as f64 - y as f64).powi(2) / (x + y) as f64)
                .sum()
        };
        let counts = |runs: &[Vec<EF>], k: usize| {
            let mut c = vec![0usize; BUCKETS];
            for m in runs {
                c[bucket(m[k])] += 1;
            }
            c
        };
        let (a, b) = (messages(&witnesses[0]), messages(&witnesses[1]));
        let n = a[0].len();
        assert_eq!(n, b[0].len());
        // About the 0.9999999 quantile of chi-square of 15 degrees of freedom.
        let bound = 60.0;
        for k in (0..n).step_by((n / 24).max(1)).chain([n - 1]) {
            let (ca, cb) = (counts(&a, k), counts(&b, k));
            assert!(chi_uniform(&ca) < bound, "message {k}: {ca:?}");
            assert!(chi_uniform(&cb) < bound, "message {k}: {cb:?}");
            assert!(chi_two(&ca, &cb) < bound, "message {k}: {ca:?} {cb:?}");
        }
        // The messages in the clear, under pads of zero: one value per message of
        // the walk for a witness, which the tests refuse.
        let clear: Vec<Vec<EF>> = (0..RUNS)
            .map(|_| {
                let (proof, _) = prove_end_forged(
                    &graph,
                    &pcs,
                    &[&witnesses[0]],
                    &[],
                    &[],
                    super::super::proof::HONEST,
                    EndForge {
                        zero_pads: true,
                        ..EndForge::default()
                    },
                    &mut new_transcript(b"u"),
                )
                .unwrap();
                proof.zk.unwrap().messages
            })
            .collect();
        assert!(chi_uniform(&counts(&clear, 0)) > bound);
        assert!(chi_two(&counts(&clear, 0), &counts(&a, 0)) > bound);
    }

    /// The graph of three consumers of `proof`'s tests under masks: an element-wise
    /// product, a sum, a scaling and a batch.
    #[test]
    fn masked_three_consumers() {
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
        // Another input than the committed one.
        let pcs = MaskedTrivial;
        let public = statement(&graph, &pcs, &w).unwrap();
        let other = w.mutated("x", 1, F::ONE).unwrap();
        let (proof, _) = prove(&graph, &pcs, &other, &mut new_transcript(b"g")).unwrap();
        assert!(verify(&graph, &pcs, &public, &proof, &mut new_transcript(b"g")).is_err());
    }

    /// The rescaled linear layer of `proof`'s tests under masks: a grouped product, a
    /// rescale, range checks; a remainder off by one is rejected.
    #[test]
    fn masked_rescaled_layer() {
        let mut rng = SmallRng::seed_from_u64(62);
        let lx = Layout::new(&[("g", 3), ("t", 5), ("in", 6)]).unwrap();
        let lw = Layout::new(&[("out", 4), ("in", 6)]).unwrap();
        let lo = Layout::new(&[("g", 3), ("t", 5), ("out", 4)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 12);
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
        let q: Vec<i64> = acc_i.iter().map(|&a| a >> 6).collect();
        given.insert("q", to(&lo, &q));
        let full = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        run(&graph, &full).unwrap();
        let bad = full.mutated("q.rem", 0, F::ONE).unwrap();
        assert!(run(&graph, &bad).is_err());
        let bad = full.mutated("q", 0, F::ONE).unwrap();
        assert!(run(&graph, &bad).is_err());

        // A message, a message of the end, a grinding witness and an opened value
        // changed, and a wrong output, are refused.
        let pcs = MaskedTrivial;
        let public = statement(&graph, &pcs, &full).unwrap();
        let (proof, _) = prove(&graph, &pcs, &full, &mut new_transcript(b"g")).unwrap();
        let check = |p: &ProofOf<MaskedTrivial>, public: &crate::gkr::Public<_>| {
            verify(&graph, &pcs, public, p, &mut new_transcript(b"g"))
        };
        check(&proof, &public).unwrap();
        let z = proof.zk.as_ref().unwrap();
        for i in [0, z.messages.len() / 2, z.messages.len() - 1] {
            let mut bad = proof.clone();
            bad.zk.as_mut().unwrap().messages[i] += EF::ONE;
            assert!(check(&bad, &public).is_err(), "message {i}");
        }
        for j in [0, z.finish.messages.len() / 3, z.finish.messages.len() - 1] {
            let mut bad = proof.clone();
            bad.zk.as_mut().unwrap().finish.messages[j] += EF::ONE;
            assert!(check(&bad, &public).is_err(), "end message {j}");
        }
        let mut bad = proof.clone();
        bad.zk.as_mut().unwrap().finish.openings[0][0][0] += F::ONE;
        assert!(check(&bad, &public).is_err());
        let mut wrong = public.clone();
        wrong.outputs.get_mut("y").unwrap().evals_mut()[3] += F::ONE;
        assert!(check(&proof, &wrong).is_err());
    }

    /// A transcript whose challenges ignore what it observes: under it, every message
    /// of a masked proof is the plain message of fixed challenges plus a linear form
    /// of the pads and masks, so that its distribution is exactly a coset of the
    /// forms' span, which a test reads off a few proofs.
    #[derive(Clone)]
    struct Blind(crate::sumcheck::ProofTranscript);

    impl p3_challenger::CanObserve<F> for Blind {
        fn observe(&mut self, _: F) {}
    }
    impl p3_challenger::CanObserve<p3_symmetric::MerkleCap<F, [F; 4]>> for Blind {
        fn observe(&mut self, _: p3_symmetric::MerkleCap<F, [F; 4]>) {}
    }
    impl p3_challenger::CanSample<F> for Blind {
        fn sample(&mut self) -> F {
            p3_challenger::CanSample::<F>::sample(&mut self.0)
        }
    }
    impl p3_challenger::CanSampleBits<usize> for Blind {
        fn sample_bits(&mut self, bits: usize) -> usize {
            p3_challenger::CanSampleBits::<usize>::sample_bits(&mut self.0, bits)
        }
    }
    impl p3_challenger::CanSampleUniformBits<F> for Blind {
        fn sample_uniform_bits<const RESAMPLE: bool>(
            &mut self,
            bits: usize,
        ) -> std::result::Result<usize, p3_challenger::ResamplingError> {
            p3_challenger::CanSampleUniformBits::<F>::sample_uniform_bits::<RESAMPLE>(
                &mut self.0,
                bits,
            )
        }
    }
    impl p3_challenger::FieldChallenger<F> for Blind {}
    impl p3_challenger::GrindingChallenger for Blind {
        type Witness = F;
        fn grind(&mut self, bits: usize) -> F {
            p3_challenger::GrindingChallenger::grind(&mut self.0, bits)
        }
    }
    impl Transcript<F, EF> for Blind {
        fn fork(&self) -> Option<Self> {
            Some(self.clone())
        }
    }

    /// The rank of `rows` over the extension.
    fn rank(mut rows: Vec<Vec<EF>>) -> usize {
        use p3_field::Field;
        let n = rows.first().map_or(0, Vec::len);
        let mut r = 0;
        for col in 0..n {
            let Some(p) = (r..rows.len()).find(|&i| !rows[i][col].is_zero()) else {
                continue;
            };
            rows.swap(r, p);
            let inv = rows[r][col].inverse();
            let pivot: Vec<EF> = rows[r].iter().map(|&x| x * inv).collect();
            for (i, row) in rows.iter_mut().enumerate() {
                if i != r && !row[col].is_zero() {
                    let k = row[col];
                    row.iter_mut().zip(&pivot).for_each(|(x, &y)| *x -= k * y);
                }
            }
            rows[r] = pivot;
            r += 1;
        }
        r
    }

    /// The messages of a masked proof, the walk's and the end's, hide the witness
    /// with their correlations (M11): under fixed challenges, every linear
    /// combination of the messages which is constant over the proofs of one witness,
    /// i.e. which vanishes on the span `U` of their differences, has the same value
    /// for another witness of the same statement, i.e. the difference of their
    /// messages is in `U`, and both witnesses span the same `U`. The controls, the
    /// walk's messages under one pad and all under pads and masks of zero, fail it.
    /// Under fixed challenges the messages are affine in the randomness, so that the
    /// test is exact, but for the span of `n + 8` proofs.
    #[test]
    #[ignore]
    fn masked_messages_hide_correlations() {
        let layout = Layout::new(&[("t", 3), ("e", 4)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "correlations");
        let x = b.input("x", &layout).unwrap();
        let sq = b.hadamard("sq", x, x, "activation").unwrap();
        let y = b.sum("y", sq, "e", "activation").unwrap();
        b.output(y);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let values: Vec<i64> = vec![3, -7, 11, 2, 5, 8, -1, 4, 9, -6, 0, 13];
        let mut swapped = values.clone();
        swapped.swap(0, 2);
        let witnesses: Vec<Witness> = [values, swapped]
            .iter()
            .map(|v| {
                let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
                let mut w = Witness::default();
                w.insert("x", Tensor::from_values(layout.clone(), &f).unwrap());
                w
            })
            .collect();
        // The hiding WHIR, whose stacks' tails hide the values the end opens (the
        // trivial commitment opens them in the clear), under a fresh key in every
        // proof: under fixed challenges, the proofs of one key open its published
        // stacks at one point, which the openings of `m11.md` §5 do not.
        let messages = |w: &Witness, end: EndForge| -> Vec<EF> {
            let pcs = crate::pcs::ZkWhirPcs::new(Default::default(), crate::pcs::hiding::os_seed())
                .with_masks(4);
            let (proof, _) = prove_end_forged(
                &graph,
                &pcs,
                &[w],
                &[],
                &[],
                super::super::proof::HONEST,
                end,
                &mut Blind(new_transcript(b"blind")),
            )
            .unwrap();
            let z = proof.zk.unwrap();
            [z.messages, z.finish.messages].concat()
        };
        // Whether the two witnesses' messages are distributed alike, from `runs`
        // proofs of each: the span of each's differences, and the difference of the
        // two in it.
        let alike = |end: EndForge, runs: usize| -> (bool, usize) {
            let a: Vec<Vec<EF>> = (0..runs).map(|_| messages(&witnesses[0], end)).collect();
            let b: Vec<Vec<EF>> = (0..runs).map(|_| messages(&witnesses[1], end)).collect();
            let diff = |x: &[EF], y: &[EF]| x.iter().zip(y).map(|(&p, &q)| p - q).collect();
            let ua: Vec<Vec<EF>> = a[1..].iter().map(|m| diff(m, &a[0])).collect();
            let ub: Vec<Vec<EF>> = b[1..].iter().map(|m| diff(m, &b[0])).collect();
            let (ra, rb) = (rank(ua.clone()), rank(ub));
            let with = rank([ua, vec![diff(&b[0], &a[0])]].concat());
            (ra == rb && with == ra, ra)
        };
        let n = messages(&witnesses[0], EndForge::default()).len();
        // The span has at most `n` dimensions; `n + 8` proofs span it but with
        // probability below `2^-500`.
        let (honest, dim) = alike(EndForge::default(), n + 8);
        eprintln!("{n} messages, their differences span {dim}");
        assert!(honest, "the messages of two witnesses differ");
        let (reused, _) = alike(
            EndForge {
                reuse_pads: true,
                ..EndForge::default()
            },
            n + 8,
        );
        assert!(!reused, "the control under one pad passes");
        let (clear, _) = alike(
            EndForge {
                zero_pads: true,
                ..EndForge::default()
            },
            8,
        );
        assert!(!clear, "the control in the clear passes");
    }
}
