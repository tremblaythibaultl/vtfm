//! The graph prover on the toy model of M4: one block of v2 in miniature, proven and
//! verified under the commit policies and the groupings, its output equal to the
//! model's, and rejected under a mutation of each class of advice at the relation
//! which binds that class. The small toy has sizes which are not powers of two (3
//! groups of 5 tokens, 6 lanes, 10 hidden); the toy of 2^12 tokens and the mutation
//! of every committed tensor are `#[ignore]` and run with
//! `cargo test --release --test gkr -- --ignored`.

use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use rayon::prelude::*;
use zktfm::gkr::toy::{Toy, ToyDims};
use zktfm::gkr::{
    CommitPolicy, CostSheet, GkrError, Graph, Kind, Witness, complete, prove, statement, verify,
};
use zktfm::logup::Grouping;
use zktfm::pcs::{Digest, Member, Opened, Pcs, PcsError, TrivialPcs, WhirPcs};
use zktfm::poly::{EF, F, Tensor};
use zktfm::sumcheck::{Claim, Transcript, new_transcript};

mod common;
use common::{first_real, forge};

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

/// Refused at `relation`, or, when the trivial commitment is masked (M11), at the
/// end of the proof.
fn rejected_at(result: &Result<(), GkrError>, relation: &str) -> bool {
    matches!(result, Err(GkrError::Rejected(m)) if m.starts_with(relation)
        || Pcs::<F, EF>::masked(&TrivialPcs))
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
    // The mutations are independent: one proof each, in parallel.
    expected.par_iter().for_each(|&(name, relation)| {
        let result = mutated(&graph, &given, name);
        assert!(rejected_at(&result, relation), "{name}: {result:?}");
    });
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
    type Commitment = Vec<Digest>;
    type ProverData = Option<Vec<Vec<F>>>;
    type Opening = Vec<Vec<F>>;

    fn name(&self) -> &'static str {
        "trivial without the padding"
    }

    fn commit(
        &self,
        members: &[(&Tensor<F>, bool)],
    ) -> zktfm::pcs::Result<(Vec<Digest>, Option<Vec<Vec<F>>>)> {
        Pcs::<F, EF>::commit(&TrivialPcs, members)
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Vec<Digest>, t: &mut T) {
        Pcs::<F, EF>::observe(&TrivialPcs, commitment, t)
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Option<Vec<Vec<F>>>,
        members: &[Member],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> zktfm::pcs::Result<Vec<Vec<F>>> {
        TrivialPcs.open(data, members, claims, t)
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &Vec<Digest>,
        claims: &[(usize, &Claim<EF>)],
        opening: &Vec<Vec<F>>,
        t: &mut T,
    ) -> zktfm::pcs::Result<()> {
        let loose: Vec<Member> = members
            .iter()
            .map(|m| Member::new(m.layout.clone(), false))
            .collect();
        TrivialPcs.verify(&loose, commitment, claims, opening, t)
    }

    fn commitment_bytes(&self, c: &Vec<Digest>) -> usize {
        32 * c.len()
    }

    fn opening_bytes(&self, opening: &Vec<Vec<F>>) -> usize {
        8 * opening.iter().map(Vec::len).sum::<usize>()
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
    assert_eq!(forged.groups, true_statement.groups);
    assert_ne!(forged.outputs["res2"], toy.output().unwrap());
    run_with(&NoPaddingCheck, &graph, &bad, &bad).unwrap();
    let result = run_with(&TrivialPcs, &graph, &bad, &bad);
    assert!(
        matches!(&result, Err(GkrError::Pcs(e)) if e.to_string().contains("padded position"))
            || (Pcs::<F, EF>::masked(&TrivialPcs) && matches!(&result, Err(GkrError::Rejected(_)))),
        "{result:?}"
    );
    // WHIR commits the real positions only: the padded values are not committed, so
    // that the claims which count them are not those of the commitment.
    let result = run_with(&WhirPcs::default(), &graph, &bad, &bad);
    assert!(rejected_by_pcs(&result, "not the committed"), "{result:?}");
}

fn rejected_by_pcs<T: std::fmt::Debug>(result: &Result<T, GkrError>, why: &str) -> bool {
    matches!(result, Err(GkrError::Pcs(PcsError::Rejected(m))) if m.contains(why))
}

/// The small toy under WHIR: it proves and verifies, and is rejected when a value
/// of the opening or a message of a WHIR proof changes, and when the opening of
/// the advice comes from the proof of another statement. A committed value proven
/// otherwise is the test `committed_table` of `gkr::proof`, under both commitments.
#[test]
fn small_toy_under_whir() {
    let policy = CommitPolicy::default();
    let (_, graph, witness) = setup(ToyDims::small(), policy, 12, Grouping::PerTable);
    let pcs = WhirPcs::default();
    run_with(&pcs, &graph, &witness, &witness).unwrap();

    let public = statement(&graph, &pcs, &witness).unwrap();
    // The values and the messages of the openings.
    let prove_on = |label: &[u8]| {
        prove(&graph, &pcs, &witness, &mut new_transcript(label))
            .unwrap()
            .0
    };
    let proof = prove_on(b"toy");
    let verdict = |p: &zktfm::gkr::ProofOf<WhirPcs>, label: &[u8]| {
        verify(&graph, &pcs, &public, p, &mut new_transcript(label))
    };
    verdict(&proof, b"toy").unwrap();
    let last = proof.openings.len() - 1;
    let mut bad = proof.clone();
    bad.openings[last].0[0].values[0] += EF::ONE;
    assert!(verdict(&bad, b"toy").is_err());
    let mut bad = proof.clone();
    bad.openings[last].0[0].whir.whir.final_pow_witness += F::ONE;
    assert!(rejected_by_pcs(&verdict(&bad, b"toy"), "WHIR"));
    // The advice's opening of the proof of another statement, here another label,
    // which is valid there: replayed here, its values are those of other points.
    let other = prove_on(b"other toy");
    verify(
        &graph,
        &pcs,
        &public,
        &other,
        &mut new_transcript(b"other toy"),
    )
    .unwrap();
    let mut bad = proof.clone();
    bad.openings[last] = other.openings[last].clone();
    let result = verdict(&bad, b"toy");
    assert!(rejected_by_pcs(&result, "not the committed"), "{result:?}");
}

/// The small toy under WHIR makes the same proof on any number of threads: its
/// grinding returns the smallest witness, not the first a thread finds.
#[test]
fn same_proof_on_any_threads() {
    let policy = CommitPolicy::default();
    let (_, graph, witness) = setup(ToyDims::small(), policy, 12, Grouping::PerTable);
    let pcs = WhirPcs::default();
    let proofs: Vec<String> = [1, 3, 8]
        .into_iter()
        .map(|threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let proof = pool.install(|| prove(&graph, &pcs, &witness, &mut new_transcript(b"toy")));
            let p = proof.unwrap().0;
            let openings = serde_json::to_string(&p.openings).unwrap();
            format!("{:?}{:?}{openings}", p.advice, p.steps)
        })
        .collect();
    assert!(proofs.iter().all(|p| *p == proofs[0]));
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
