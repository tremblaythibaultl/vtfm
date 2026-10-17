//! The graph prover on the toy model of M4: one block of v2 in miniature, proven and
//! verified under the commit policies and the groupings, its output equal to the
//! model's, and rejected under a mutation of each class of advice at the relation
//! which binds that class. The small toy has sizes which are not powers of two (3
//! groups of 5 tokens, 6 lanes, 10 hidden); the toy of 2^12 tokens and the mutation
//! of every committed tensor are `#[ignore]` and run with
//! `cargo test --release --test gkr -- --ignored`.

use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use zktfm::gkr::toy::{Toy, ToyDims};
use zktfm::gkr::{
    CommitPolicy, CostSheet, GkrError, Graph, Kind, Witness, complete, evaluate, prove, statement,
    verify,
};
use zktfm::logup::Grouping;
use zktfm::pcs::{Digest, Pcs, TrivialPcs};
use zktfm::poly::{EF, F, Layout, Tensor, embed, unembed};
use zktfm::sumcheck::{Claim, Transcript, new_transcript};

fn setup(
    dims: ToyDims,
    policy: CommitPolicy,
    limb_bits: u32,
    grouping: Grouping,
) -> (Toy, Graph, Witness) {
    let toy = Toy::new(dims).unwrap();
    let graph = toy.graph(policy.clone(), limb_bits, grouping).unwrap();
    let given = toy.witness(&policy).unwrap();
    let witness = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    (toy, graph, witness)
}

/// Prove and verify under a commitment against the statement of `public`; the
/// transcripts end in the same state when the proof is accepted.
fn run_with<P: Pcs<F, EF>>(
    pcs: &P,
    graph: &Graph,
    public: &Witness,
    witness: &Witness,
) -> Result<CostSheet, GkrError> {
    let public = statement(graph, pcs, public)?;
    let mut tp = new_transcript(b"toy");
    let (proof, sheet) = prove(graph, pcs, witness, &mut tp)?;
    let mut tv = new_transcript(b"toy");
    verify(graph, pcs, &public, &proof, &mut tv)?;
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );
    Ok(sheet)
}

fn run(graph: &Graph, witness: &Witness) -> Result<CostSheet, GkrError> {
    run_with(&TrivialPcs, graph, witness, witness)
}

/// What a forging prover commits to for given advice: the limbs it is not given and
/// the multiplicities derived from that advice, as `complete` derives them, where they
/// exist. A value
/// outside its range gets limbs which recompose to it, the top one taking what the
/// others leave, and a value off the padding gets it all in its first limb; a tuple
/// outside its table is left out of the multiplicities. Every relation but the one
/// the advice breaks then holds.
fn forge(graph: &Graph, given: &Witness) -> Witness {
    let mut probe = given.clone();
    for n in &graph.nodes {
        if matches!(n.kind, Kind::Limb { .. } | Kind::Multiplicity { .. })
            && !given.values.contains_key(&n.name)
        {
            probe.insert(&n.name, Tensor::zeros(n.layout.clone()));
        }
    }
    let values = evaluate(graph, &probe.values, false, &mut CostSheet::default()).unwrap();
    let mut out = given.clone();
    for n in &graph.nodes {
        let Kind::Limb { of, check, k } = &n.kind else {
            continue;
        };
        if given.values.contains_key(&n.name) {
            continue;
        }
        let value = &values[*of];
        let mask = value.layout().mask_table::<F>();
        let w = graph.limb_bits;
        let bias = if check.is_signed() {
            1i64 << (check.bits() - 1)
        } else {
            0
        };
        let top = check.limbs() - 1;
        let evals: Vec<F> = value
            .evals()
            .iter()
            .zip(&mask)
            .map(|(&v, m)| {
                if m.is_zero() {
                    return if *k == 0 { v } else { F::ZERO };
                }
                let low = |j: usize| -> F {
                    match unembed(v) {
                        Ok(z) => {
                            embed::<F>(((z + bias) >> (w * j as u32)) & ((1 << check.width(j)) - 1))
                        }
                        Err(_) => F::ZERO,
                    }
                };
                if *k < top {
                    low(*k)
                } else {
                    let rest: F = (0..top)
                        .map(|j| low(j) * F::from_u64(1 << (w * j as u32)))
                        .sum();
                    (v + embed::<F>(bias) - rest) * F::from_u64(1 << (w * top as u32)).inverse()
                }
            })
            .collect();
        out.insert(&n.name, Tensor::new(n.layout.clone(), evals).unwrap());
    }
    let limbs = evaluate(
        graph,
        &{
            let mut p = out.clone();
            for n in &graph.nodes {
                if matches!(n.kind, Kind::Multiplicity { .. }) {
                    p.insert(&n.name, Tensor::zeros(n.layout.clone()));
                }
            }
            p.values
        },
        false,
        &mut CostSheet::default(),
    )
    .unwrap();
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let table = graph.table(inst.table().name()).unwrap();
        let mut counts = vec![0u64; inst.table().padded_size()];
        for &m in graph.logup.members(i) {
            let site = &graph.sites[m];
            let mask = site.shape.layout().mask_table::<F>();
            for x in (0..mask.len()).filter(|&x| !mask[x].is_zero()) {
                let tuple: Vec<F> = site
                    .columns
                    .iter()
                    .zip(site.shape.columns())
                    .map(|(&c, (_, scale))| limbs[c].evals()[x] * *scale)
                    .collect();
                if let Some(j) = table.row_of(&tuple) {
                    counts[j] += 1;
                }
            }
        }
        let name = inst.multiplicity_name();
        let layout = graph.node(&name).unwrap().layout.clone();
        out.insert(
            &name,
            Tensor::new(layout, counts.into_iter().map(F::from_u64).collect()).unwrap(),
        );
    }
    out
}

/// The first real entry of a committed tensor.
fn first_real(graph: &Graph, name: &str) -> usize {
    let mask = graph.node(name).unwrap().layout.mask_table::<F>();
    (0..mask.len()).find(|&x| !mask[x].is_zero()).unwrap()
}

/// The verifier's verdict on advice changed by one in one real entry, with the limbs
/// and multiplicities forged from the changed advice and the outputs it implies, so
/// that the statement is the forger's own.
fn mutated(graph: &Graph, given: &Witness, name: &str) -> Result<(), GkrError> {
    let bad = forge(
        graph,
        &given.mutated(name, first_real(graph, name), F::ONE)?,
    );
    run_with(&TrivialPcs, graph, &bad, &bad).map(|_| ())
}

/// The same for a tensor the forger derives, a limb or a multiplicity, changed after
/// the derivation at its first real entry below `bound`; the multiplicities of a
/// changed limb are counted again.
fn mutated_derived(graph: &Graph, given: &Witness, name: &str, bound: u64) -> Result<(), GkrError> {
    let forged = forge(graph, given);
    let mask = graph.node(name)?.layout.mask_table::<F>();
    let index = (0..mask.len())
        .find(|&x| !mask[x].is_zero() && forged.values[name].evals()[x].as_canonical_u64() < bound)
        .unwrap();
    let mut bad = forged.mutated(name, index, F::ONE)?;
    if matches!(graph.node(name)?.kind, Kind::Limb { .. }) {
        bad = forge(graph, &bad);
    }
    run_with(&TrivialPcs, graph, &bad, &bad).map(|_| ())
}

fn rejected_at(result: &Result<(), GkrError>, relation: &str) -> bool {
    matches!(result, Err(GkrError::Rejected(m)) if m.starts_with(relation))
}

/// The small toy under the default policy, its output that of the model and of the
/// statement, the forged completion of the honest advice the honest witness, and the
/// counts of the cost sheet against the graph.
#[test]
fn small_toy() {
    let policy = CommitPolicy::default();
    let (toy, graph, witness) = setup(ToyDims::small(), policy.clone(), 12, Grouping::PerTable);
    let public = statement(&graph, &TrivialPcs, &witness).unwrap();
    assert_eq!(public.outputs["res2"], toy.output().unwrap());
    assert!(toy.pairs_beyond().unwrap() > 0);
    let forged = forge(&graph, &toy.witness(&policy).unwrap());
    assert_eq!(forged.values, witness.values);
    let total = run(&graph, &witness).unwrap().total();
    let d = toy.dims;
    // One exponential lookup per pair, one GELU lookup per hidden value and one
    // powers-of-two lookup per token; the remainders in [0, E) are range checks.
    let lookups = (d.pairs() + d.num_tokens() * d.hidden + d.num_tokens()) as u64;
    assert_eq!(total.lookups, lookups);
    assert!(total.range_limbs >= total.range_checks);
    assert!(total.committed_entries > 0 && total.seconds > 0.0);
}

/// The quotients reduced through, and the residual stream cut, both verify; the cut
/// commits the stream and the reduced quotients commit less and have fewer
/// zero-checks.
#[test]
fn commit_policies() {
    let run_policy = |policy: CommitPolicy| {
        let (_, graph, witness) = setup(ToyDims::small(), policy, 12, Grouping::PerTable);
        run(&graph, &witness).unwrap()
    };
    let base = run_policy(CommitPolicy::default());
    let reduced = run_policy(CommitPolicy::reduced_quotients());
    let cut = run_policy(CommitPolicy::default().with_cut("stream"));
    assert!(reduced.total().committed_entries < base.total().committed_entries);
    assert!(cut.total().committed_entries > base.total().committed_entries);
    let zero = |s: &CostSheet| s.by_kind().get("zerocheck").map_or(0, |c| c.sumcheck_terms);
    assert!(zero(&reduced) < zero(&base));
}

/// Every class of derived tensor can be cut (plan, Section 3.9): the activations,
/// many of which are nonzero on the padding, the scores, the stream, and the
/// quotients reduced through.
#[test]
fn every_class_can_be_cut() {
    for policy in [
        CommitPolicy::default().with_cut("activation"),
        CommitPolicy::default().with_cut("scores"),
        CommitPolicy::default().with_cut("stream"),
        CommitPolicy::reduced_quotients().with_cut("quotient"),
    ] {
        let (_, graph, witness) = setup(ToyDims::small(), policy.clone(), 12, Grouping::PerTable);
        let cut = graph
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.kind,
                    Kind::Derived {
                        committed: true,
                        ..
                    }
                )
            })
            .count();
        assert!(cut > 0, "{}", policy.describe());
        run(&graph, &witness).unwrap_or_else(|e| panic!("{}: {e}", policy.describe()));
    }
}

/// The three groupings of the lookups verify.
#[test]
fn groupings() {
    for grouping in [Grouping::PerSite, Grouping::PerChunk] {
        let (_, graph, witness) = setup(ToyDims::small(), CommitPolicy::default(), 12, grouping);
        run(&graph, &witness).unwrap();
    }
}

/// One mutation per class of advice, the limbs and multiplicities forged from it so
/// that only the relations which bind the changed tensor fail, rejected at the
/// relation expected: the lookups run first, so that a tensor which a lookup binds is
/// rejected there, and the others at their zero-check.
#[test]
fn mutations_are_rejected() {
    let policy = CommitPolicy::default();
    let (toy, graph, _) = setup(ToyDims::small(), policy.clone(), 12, Grouping::PerTable);
    let given = toy.witness(&policy).unwrap();
    let expected = [
        ("attn.q", "lookup exp"),
        ("attn.q.rem", "zero-check attn.q:rescale"),
        ("mlp.1.rem", "zero-check mlp.1:rescale"),
        ("attn.max", "lookup exp"),
        ("attn.e", "lookup exp"),
        ("attn.exp.rem", "lookup exp"),
        ("attn.beyond", "lookup exp"),
        ("attn.y", "zero-check attn.div"),
        ("attn.div.rem", "zero-check attn.div"),
        ("ln.mean", "zero-check ln.mean"),
        ("ln.mean.rem", "zero-check ln.mean"),
        ("ln.var", "zero-check ln.var"),
        ("ln.var.rem", "lookup lnrem"),
        ("ln.exp", "lookup lnpow"),
        ("ln.pow.a", "lookup lnpow"),
        ("ln.pow.c", "lookup lnpow"),
        ("ln.pow.f", "lookup lnpow"),
        ("ln.mantissa", "zero-check ln.mantissa"),
        ("ln.mantissa.rem", "lookup range"),
        ("ln.rsqrt", "lookup range"),
        ("ln", "zero-check ln:rescale"),
        ("ln.rem", "zero-check ln:rescale"),
        ("mlp.gelu", "lookup gelu"),
    ];
    for (name, relation) in expected {
        let result = mutated(&graph, &given, name);
        assert!(rejected_at(&result, relation), "{name}: {result:?}");
    }
    let limb = graph
        .nodes
        .iter()
        .find(|n| matches!(n.kind, Kind::Limb { .. }))
        .unwrap();
    let Kind::Limb { of, check, k } = limb.kind else {
        unreachable!()
    };
    let recompose = format!("zero-check {}:recompose", graph.nodes[of].name);
    // An entry below the top of its range, which stays in it: only the recomposition
    // fails.
    let top = (1u64 << check.width(k)) - 1;
    let result = mutated_derived(&graph, &given, &limb.name, top);
    assert!(
        rejected_at(&result, &recompose),
        "{}: {result:?}",
        limb.name
    );
    let result = mutated_derived(&graph, &given, "exp/mult", u64::MAX);
    assert!(rejected_at(&result, "lookup exp"), "exp/mult: {result:?}");
}

/// Every committed tensor of the small toy mutated in turn, under both quotient
/// policies, the derived limbs and multiplicities forged from the change.
#[test]
#[ignore = "one proof per committed tensor; run with --release -- --ignored"]
fn every_mutation_is_rejected() {
    for policy in [CommitPolicy::default(), CommitPolicy::reduced_quotients()] {
        let (toy, graph, _) = setup(ToyDims::small(), policy.clone(), 12, Grouping::PerTable);
        let given = toy.witness(&policy).unwrap();
        let mut n = 0;
        for node in &graph.nodes {
            let result = match node.kind {
                Kind::Input | Kind::Param | Kind::Advice => mutated(&graph, &given, &node.name),
                Kind::Limb { .. } | Kind::Multiplicity { .. } => {
                    mutated_derived(&graph, &given, &node.name, u64::MAX)
                }
                _ => continue,
            };
            assert!(
                matches!(result, Err(GkrError::Rejected(_))),
                "{}: {result:?}",
                node.name
            );
            n += 1;
        }
        assert!(n > 50);
    }
}

/// The trivial commitment without its check of the padding.
struct NoPaddingCheck;

impl Pcs<F, EF> for NoPaddingCheck {
    type Commitment = Digest;
    type ProverData = ();
    type Opening = Vec<F>;

    fn commit(&self, tensor: &Tensor<F>) -> (Digest, ()) {
        Pcs::<F, EF>::commit(&TrivialPcs, tensor)
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Digest, t: &mut T) {
        Pcs::<F, EF>::observe(&TrivialPcs, commitment, t)
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        data: &(),
        tensor: &Tensor<F>,
        claim: &Claim<EF>,
        t: &mut T,
    ) -> Vec<F> {
        TrivialPcs.open(data, tensor, claim, t)
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        layout: &Layout,
        _zero_padded: bool,
        commitment: &Digest,
        claim: &Claim<EF>,
        opening: &Vec<F>,
        t: &mut T,
    ) -> zktfm::pcs::Result<()> {
        TrivialPcs.verify(layout, false, commitment, claim, opening, t)
    }

    fn commitment_bytes(&self, _: &Digest) -> usize {
        32
    }

    fn opening_bytes(&self, opening: &Vec<F>) -> usize {
        8 * opening.len()
    }
}

/// A forgery through the padding. The queries and the keys of token 0 of group 0
/// get `2^8` on the first padded lane, their remainders `−2^(8 + s)` there and their
/// limbs whatever recomposes, so that every rescale and recomposition holds; the
/// score of that query and key grows by `2^16`, i.e. by 1, and the forger runs the model on from the
/// changed score, so that every relation of the walk holds and the output is not the
/// model's. Without the check of the padding the forgery is accepted; with it, the
/// opening of the queries rejects it.
#[test]
fn padded_advice_is_rejected() {
    let policy = CommitPolicy::default();
    let (toy, graph, honest) = setup(ToyDims::small(), policy.clone(), 12, Grouping::PerTable);
    let forward = toy.forward_with(&|s| s.data[0] += 1 << 16).unwrap();
    let mut given = toy.witness_from(&policy, &forward).unwrap();
    let lane = toy.dims.lanes;
    for site in ["attn.q", "attn.k"] {
        let index = graph.node(site).unwrap().layout.flat_index(&[0, 0, lane]);
        let shift = toy.params.layers[site].shift;
        given = given.mutated(site, index, F::from_u64(1 << 8)).unwrap();
        given = given
            .mutated(
                &format!("{site}.rem"),
                index,
                -F::from_u64(1 << (8 + shift)),
            )
            .unwrap();
    }
    let bad = forge(&graph, &given);
    let forged = statement(&graph, &TrivialPcs, &bad).unwrap();
    let true_statement = statement(&graph, &TrivialPcs, &honest).unwrap();
    assert_eq!(forged.commitments, true_statement.commitments);
    assert_ne!(forged.outputs["res2"], toy.output().unwrap());
    run_with(&NoPaddingCheck, &graph, &bad, &bad).unwrap();
    let result = run_with(&TrivialPcs, &graph, &bad, &bad);
    assert!(
        matches!(&result, Err(GkrError::Pcs(e)) if e.to_string().contains("padded position")),
        "{result:?}"
    );
}

/// The acceptance toy: 2^12 tokens in 64 groups of 64, 32 lanes and 64 hidden, with
/// limbs of 20 bits.
#[test]
#[ignore = "2^12 tokens; run with --release -- --ignored"]
fn acceptance_toy() {
    let start = Instant::now();
    let policy = CommitPolicy::default();
    let (toy, graph, witness) = setup(
        ToyDims::acceptance(),
        policy.clone(),
        20,
        Grouping::PerTable,
    );
    let beyond = toy.pairs_beyond().unwrap();
    assert!(beyond > 0 && beyond < toy.dims.pairs());
    eprintln!("witness {:.2} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    run(&graph, &witness).unwrap();
    eprintln!("prove and verify {:.2} s", start.elapsed().as_secs_f64());
    let given = toy.witness(&policy).unwrap();
    assert!(rejected_at(
        &mutated(&graph, &given, "attn.e"),
        "lookup exp"
    ));
}
