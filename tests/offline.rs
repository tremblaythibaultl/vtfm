//! The offline phase (`docs/architecture/09-one-time.md`): the proof of phase A of
//! an exported v2 run, `KV = PhaseA(W, X)`, cut into chunks, and the binding of the
//! chunks, the boundaries and the cache. The last block of the small case is proven
//! in `cargo test`; the three cuts of the small case, the runs at N = 128, the
//! mutation of every class of advice and the binding tests are `#[ignore]` and run
//! with `cargo test --release --test offline -- --ignored`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use vtfm::gkr::{CostSheet, GkrError, Graph, Kind, Witness, complete};
use vtfm::model::export::export_dir_v2;
use vtfm::model::{NullSink, Ops, Params, Run, phase_a_block};
use vtfm::pcs::{Digest, TrivialPcs, WhirPcs};
use vtfm::poly::{EF, Evals, F, Tensor};
use vtfm::sumcheck::new_transcript;
use vtfm::tabpfn::chunk::{
    Chunk, Cut, boundary_group, boundary_layouts, com_x_layouts, plan, stream_name,
};
use vtfm::tabpfn::chunk_advice::{chunk_witness, train_dims};
use vtfm::tabpfn::offline::{
    self, Offline, Statement, TrustedTraining, chunk_graph, commit_inputs,
};
use vtfm::tabpfn::{
    self, ComW, Commitments, Settings, TabpfnError, Trusted, cache_tensor, com_w_digest,
    com_w_layouts, commit_params, setup::com_w_groups,
};

mod common;
use common::{first_real, forge, holds};

const SMALL: &str = "small_segment_N40";

fn load(run: &str) -> Option<(Params, Run)> {
    let dir = export_dir_v2();
    let params_path = dir.join("params.safetensors");
    let run_path = dir.join(format!("run_{run}.safetensors"));
    if !Path::new(&params_path).exists() || !Path::new(&run_path).exists() {
        eprintln!("skipping: no v2 export of {run} in {}", dir.display());
        return None;
    }
    let params = Params::load(&params_path).unwrap();
    let run = Run::load(&run_path).unwrap();
    run.check_against(&params).unwrap();
    Some((params, run))
}

struct Setup {
    params: Params,
    run: Run,
    com_w: Commitments<TrivialPcs>,
    com_x: Commitments<TrivialPcs>,
}

fn setup(name: &str) -> Option<Setup> {
    let (params, run) = load(name)?;
    let pcs = TrivialPcs;
    Some(Setup {
        com_w: commit_params(&pcs, &params).unwrap(),
        com_x: commit_inputs(&pcs, &run).unwrap(),
        params,
        run,
    })
}

impl Setup {
    fn trusted(&self) -> TrustedTraining<Vec<Digest>> {
        TrustedTraining::of(&self.com_w, &self.com_x, train_dims(&self.run))
    }

    fn offline(&self, cut: Cut) -> Offline<TrivialPcs> {
        Offline::new(
            &TrivialPcs,
            &self.params,
            &self.com_w,
            &self.com_x,
            &self.run,
            cut,
        )
        .unwrap()
    }

    /// The graph of a chunk and its witness before the limbs and multiplicities.
    fn chunk(&self, off: &Offline<TrivialPcs>, chunk: Chunk) -> (Graph, Witness) {
        let settings = Settings::default();
        let graph = chunk_graph(&self.params, off.dims, off.cut, chunk, &settings).unwrap();
        let given = chunk_witness(
            &graph,
            &self.params,
            &self.run,
            chunk,
            &off.tensors,
            &off.cache,
            &settings.policy,
        )
        .unwrap();
        (graph, given)
    }

    /// The verdict on a proof of a chunk's witness, made against the prover's
    /// commitments of `off` and verified against the statement they make.
    fn verdict(
        &self,
        off: &Offline<TrivialPcs>,
        graph: &Graph,
        chunk: Chunk,
        witness: &Witness,
    ) -> Result<(), TabpfnError> {
        let pcs = TrivialPcs;
        let (proof, _) =
            offline::prove_witness(&pcs, &self.com_w, &self.com_x, off, graph, chunk, witness)?;
        let trusted = self.trusted();
        let statement = statement_of(&self.params, &trusted, off)?;
        statement.verify_chunk(&pcs, &self.params, &Settings::default(), chunk, &proof)
    }
}

fn statement_of<'t>(
    params: &Params,
    trusted: &'t TrustedTraining<Vec<Digest>>,
    off: &Offline<TrivialPcs>,
) -> Result<Statement<'t, Vec<Digest>>, TabpfnError> {
    Statement::new(
        &TrivialPcs,
        params,
        trusted,
        off.cut,
        off.com_kv.commitment(),
        &off.committed,
    )
}

/// Refused at `relation`.
/// Whether a proof is rejected at a relation, or at one of several separated by
/// ` | ` when the change breaks more than one and the first instance the verifier
/// reaches is a matter of the order of its tables.
fn rejected_at(result: &Result<(), TabpfnError>, relation: &str) -> bool {
    matches!(result, Err(TabpfnError::Gkr(GkrError::Rejected(m)))
        if relation.split(" | ").any(|r| m.starts_with(r)))
}

/// The last block of the small case, cut by blocks, without its proof: the pass of
/// phase A gives the exported cache bit for bit, the chunk's advice satisfies every
/// relation of its graph, checked directly, and a changed cache entry breaks the
/// zero-check which binds it. The proofs of the relations are those of the toy
/// in the same suite.
#[test]
fn small_case_last_block_relations() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    // The digest of com_W, which the statement binds, without committing the
    // parameters: no proof is made.
    let com_w = Commitments::<TrivialPcs>::placeholder([7; 32]);
    let com_x = commit_inputs(&pcs, &run).unwrap();
    let off = Offline::new(&pcs, &params, &com_w, &com_x, &run, Cut::Block).unwrap();
    assert!(off.cache_checked);
    let last = Chunk::Block(params.arch.L - 1);
    let settings = Settings::default();
    let graph = chunk_graph(&params, off.dims, off.cut, last, &settings).unwrap();
    let given = chunk_witness(
        &graph,
        &params,
        &run,
        last,
        &off.tensors,
        &off.cache,
        &settings.policy,
    )
    .unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let at = graph
        .node("cache")
        .unwrap()
        .layout
        .flat_index(&[0, params.arch.L - 1, 0, 5, 7]);
    let bad = w.mutated("cache", at, F::ONE).unwrap();
    let last_keys = format!("zero-check block{}.cache.keys", params.arch.L - 1);
    assert!(holds(&graph, &bad).unwrap_err().starts_with(&last_keys));
}

/// The cuts and the statement, without proofs: every chunk of the three cuts of the
/// small case builds, its boundaries of the layouts of the cut; the statement refuses
/// a boundary too many or too few, and the verifier a cut other than the one it
/// expects, a chunk dropped and chunks out of order, before it reads any proof.
#[test]
fn cuts_and_statement() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let dims = train_dims(&run);
    let fake = |layouts: BTreeMap<String, vtfm::poly::Layout>| -> BTreeMap<String, Vec<Digest>> {
        layouts.into_keys().map(|n| (n, vec![[3; 32]])).collect()
    };
    let com_w: Vec<Vec<Digest>> = com_w_groups(&com_w_layouts(&params).unwrap())
        .iter()
        .map(|g| vec![[3; 32]; g.len()])
        .collect();
    let com_x: Vec<Digest> = vec![[3; 32]; com_x_layouts(&params, dims).unwrap().len()];
    let trusted = TrustedTraining {
        com_w: ComW::assume_consistent(
            com_w.clone(),
            com_w_digest(&vtfm::pcs::Pcs::<F, EF>::describe(&pcs), &params, &com_w).unwrap(),
        ),
        com_x_digest: offline::com_x_digest(&params, dims, &com_x).unwrap(),
        com_x,
        dims,
    };
    for (cut, chunks) in [(Cut::Block, 12), (Cut::Column, 133), (Cut::None, 1)] {
        let plan = plan(&params, dims, cut);
        assert_eq!(plan.len(), chunks);
        let layouts = boundary_layouts(&params, dims, cut).unwrap();
        for &chunk in &plan {
            let graph = chunk_graph(&params, dims, cut, chunk, &settings).unwrap();
            for n in &graph.nodes {
                if matches!(n.kind, Kind::Input)
                    && !["cache", "in.features", "in.targets", "in.columns"]
                        .contains(&n.name.as_str())
                {
                    assert_eq!(&n.layout, &layouts[&n.name], "{chunk:?} {}", n.name);
                }
            }
        }
        let boundaries = fake(layouts);
        let statement =
            Statement::new(&pcs, &params, &trusted, cut, &vec![[1; 32]], &boundaries).unwrap();
        // A chunk of another cut.
        let other = if cut == Cut::Column {
            Chunk::Block(0)
        } else {
            Chunk::Pre(0)
        };
        let empty = || vtfm::gkr::Proof {
            advice: None,
            steps: vec![],
            openings: vec![],
        };
        if cut != Cut::None {
            assert!(matches!(
                statement.verify_chunk(&pcs, &params, &settings, other, &empty()),
                Err(TabpfnError::Statement(_))
            ));
            let mut extra = boundaries.clone();
            extra.insert("stream99".into(), vec![[3; 32]]);
            assert!(Statement::new(&pcs, &params, &trusted, cut, &vec![[1; 32]], &extra).is_err());
            let mut missing = boundaries.clone();
            missing.pop_first();
            assert!(
                Statement::new(&pcs, &params, &trusted, cut, &vec![[1; 32]], &missing).is_err()
            );
        }
        let proof = offline::OfflineProof {
            cut,
            com_kv: vec![[1; 32]],
            boundaries: boundaries.clone(),
            chunks: plan.iter().map(|&c| (c, empty())).collect(),
        };
        let wrong = if cut == Cut::Block {
            Cut::Column
        } else {
            Cut::Block
        };
        let refused = offline::verify(&pcs, &params, &trusted, &settings, Some(wrong), &proof);
        assert!(
            matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("expected")),
            "{refused:?}"
        );
        if plan.len() > 1 {
            let mut dropped = proof.clone();
            dropped.chunks.pop();
            assert!(matches!(
                offline::verify(&pcs, &params, &trusted, &settings, None, &dropped),
                Err(TabpfnError::Statement(_))
            ));
            let mut swapped = proof.clone();
            swapped.chunks.swap(0, 1);
            assert!(matches!(
                offline::verify(&pcs, &params, &trusted, &settings, None, &swapped),
                Err(TabpfnError::Statement(_))
            ));
        }
    }
}

/// The last block of the small case, cut by blocks: the pass of phase A gives the
/// exported cache bit for bit, and the chunk's proof verifies. A run without a cache
/// gives the same com_KV.
#[test]
#[ignore]
fn small_case_last_block() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let off = s.offline(Cut::Block);
    assert!(off.cache_checked);
    let last = Chunk::Block(s.params.arch.L - 1);
    let (graph, given) = s.chunk(&off, last);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    s.verdict(&off, &graph, last, &w).unwrap();
    // A training set without an exported cache, which phase A computes: the same
    // com_KV.
    let mut bare = s.run.clone();
    bare.cache_keys.clear();
    bare.cache_values.clear();
    let pcs = TrivialPcs;
    let alone = Offline::new(&pcs, &s.params, &s.com_w, &s.com_x, &bare, Cut::Block).unwrap();
    assert!(!alone.cache_checked);
    assert_eq!(alone.com_kv.digest(), off.com_kv.digest());
}

/// A statement prepared once (`Offline::save`) and read back by a prover of one chunk
/// (`Offline::load`), under the cut by columns of the small case: the prover holds the
/// boundaries of the commitments its chunk reads alone, its statement is the one of
/// the pass, and its proof of the chunk is the same bytes. A changed value of a
/// boundary or of the cache, another `com_X` and another cut are refused.
#[test]
#[ignore]
fn prepared_statement() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let off = s.offline(Cut::Column);
    let dir = std::env::temp_dir().join(format!("vtfm-prepared-{}", std::process::id()));
    off.save(&dir, &s.com_w, &s.com_x).unwrap();
    let load = |graphs: &[&Graph], com_x: &Commitments<TrivialPcs>, cut: Cut| {
        Offline::load(&pcs, &s.params, &s.com_w, com_x, &s.run, cut, &dir, graphs)
    };
    let bytes = |off: &Offline<TrivialPcs>, graph: &Graph, chunk: Chunk| {
        let given = chunk_witness(
            graph,
            &s.params,
            &s.run,
            chunk,
            &off.tensors,
            &off.cache,
            &settings.policy,
        )
        .unwrap();
        let w = complete(graph, &given, &mut CostSheet::default()).unwrap();
        s.verdict(off, graph, chunk, &w).unwrap();
        let (proof, _) =
            offline::prove_witness(&pcs, &s.com_w, &s.com_x, off, graph, chunk, &w).unwrap();
        serde_json::to_vec(&proof).unwrap()
    };
    for chunk in [
        Chunk::Column(1, 2),
        Chunk::Post(1),
        Chunk::Block(s.params.arch.L - 1),
    ] {
        let graph = chunk_graph(&s.params, off.dims, off.cut, chunk, &settings).unwrap();
        let loaded = load(&[&graph], &s.com_x, Cut::Column).unwrap();
        assert_eq!(loaded.statement, off.statement);
        assert_eq!(loaded.committed, off.committed);
        assert_eq!(loaded.com_kv.digest(), off.com_kv.digest());
        // A column's q, k, v and y are one commitment (`chunk::boundary_group`): the
        // prover holds every boundary of a commitment its chunk reads, and no other.
        let groups: BTreeSet<String> = graph
            .nodes
            .iter()
            .filter(|n| off.committed.contains_key(&n.name))
            .map(|n| boundary_group(&n.name))
            .collect();
        let held: Vec<&String> = off
            .committed
            .keys()
            .filter(|n| groups.contains(&boundary_group(n)))
            .collect();
        assert!(loaded.tensors.keys().eq(held.iter().copied()), "{chunk:?}");
        assert_eq!(loaded.boundaries.groups().len(), groups.len(), "{chunk:?}");
        assert!(loaded.boundaries.by_name().keys().eq(loaded.tensors.keys()));
        assert!(held.len() < off.committed.len());
        assert_eq!(bytes(&loaded, &graph, chunk), bytes(&off, &graph, chunk));
    }
    // Another training set, another cut.
    let chunk = Chunk::Column(1, 2);
    let graph = chunk_graph(&s.params, off.dims, off.cut, chunk, &settings).unwrap();
    let refused =
        |r: Result<Offline<TrivialPcs>, TabpfnError>| matches!(r, Err(TabpfnError::Prepared(_)));
    let mut other = s.run.clone();
    other.train_features.data[0] += 1;
    let com_x = commit_inputs(&pcs, &other).unwrap();
    assert!(refused(load(&[&graph], &com_x, Cut::Column)));
    assert!(refused(load(&[&graph], &s.com_x, Cut::Block)));
    // A changed value of a boundary the chunk reads, then of the cache.
    for file in ["block1.item.q.c2.bin", "cache.bin"] {
        let path = dir.join(file);
        let kept = std::fs::read(&path).unwrap();
        let mut changed = kept.clone();
        changed[16] ^= 1;
        std::fs::write(&path, &changed).unwrap();
        assert!(refused(load(&[&graph], &s.com_x, Cut::Column)), "{file}");
        std::fs::write(&path, &kept).unwrap();
    }
    load(&[&graph], &s.com_x, Cut::Column).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The three cuts of the small case prove and verify; under each, the cache of
/// `com_KV` is the exported one, and a query verifies against the digest of
/// `com_KV` which the verifier of phase A returns.
#[test]
#[ignore]
fn small_case_cuts() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    for cut in [Cut::Block, Cut::Column, Cut::None] {
        let (proof, off, reports) =
            offline::prove(&pcs, &s.params, &s.com_w, &s.com_x, &s.run, cut, &settings).unwrap();
        assert_eq!(reports.len(), plan(&s.params, off.dims, cut).len());
        let digest = offline::verify(&pcs, &s.params, &s.trusted(), &settings, Some(cut), &proof)
            .unwrap_or_else(|e| panic!("{cut:?}: {e}"));
        assert_eq!(digest, off.com_kv.digest());
        // The cache under com_KV is the export's: the query against it.
        let mut tp = new_transcript(b"vtfm-query");
        let (query, qproof, _) = tabpfn::prove(
            &pcs,
            &s.params,
            &s.com_w,
            &off.com_kv,
            &s.run,
            0,
            &settings,
            &mut tp,
        )
        .unwrap();
        let trusted = Trusted {
            com_w: ComW::of(&s.com_w),
            com_kv: proof.com_kv,
            com_kv_digest: digest,
        };
        let mut tv = new_transcript(b"vtfm-query");
        tabpfn::verify(
            &pcs, &s.params, &trusted, &query, &settings, &qproof, &mut tv,
        )
        .unwrap();
    }
}

/// The runs at N = 128 cut by blocks, F = 10 and F = 30: every chunk verifies, one
/// at a time, against the statement.
#[test]
#[ignore]
fn runs_n128() {
    for name in ["cmc_s0_N128", "PhishingWebsites_s0_N128"] {
        let Some(s) = setup(name) else {
            continue;
        };
        let pcs = TrivialPcs;
        let settings = Settings::default();
        let off = s.offline(Cut::Block);
        let trusted = s.trusted();
        let statement = statement_of(&s.params, &trusted, &off).unwrap();
        for chunk in plan(&s.params, off.dims, Cut::Block) {
            let (proof, _) = offline::prove_chunk(
                &pcs, &s.params, &s.com_w, &s.com_x, &off, &s.run, chunk, &settings,
            )
            .unwrap();
            statement
                .verify_chunk(&pcs, &s.params, &settings, chunk, &proof)
                .unwrap_or_else(|e| panic!("{name} {chunk:?}: {e}"));
        }
    }
}

/// The chunk of a cut, and the classes of advice mutated in it with the relation
/// which must reject each.
type Case<'o> = (&'o Offline<TrivialPcs>, Chunk, Vec<(String, String)>);

/// One mutation per class of advice of phase A, in the chunks of both cuts which
/// hold it, the limbs and multiplicities forged from it so that only the relations
/// which bind the changed tensor fail, rejected at the relation expected.
#[test]
#[ignore]
fn mutations_are_rejected() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let by_block = s.offline(Cut::Block);
    let by_column = s.offline(Cut::Column);
    let last = s.params.arch.L - 1;
    let owned = |v: &[(&str, &str)]| -> Vec<(String, String)> {
        v.iter()
            .map(|(n, r)| (n.to_string(), r.to_string()))
            .collect()
    };
    let cases: Vec<Case> = vec![
        (
            &by_block,
            Chunk::Block(0),
            owned(&[
                ("embed.features", "zero-check embed.features:rescale"),
                ("embed.target.rem", "zero-check embed.target:rescale"),
                ("block0.feature.q", "lookup exp"),
                // A key moves the scores of every query: the index of a pair leaves
                // the table, and the part of a pair beyond the table leaves the range
                // check of its two limbs.
                ("block0.feature.k", "lookup exp | lookup range"),
                (
                    "block0.feature.v.rem",
                    "zero-check block0.feature.v:rescale",
                ),
                ("block0.feature.h0.max", "lookup exp"),
                ("block0.feature.h0.exp.rem", "lookup exp"),
                // σ = 1 on a pair within the table breaks the lookup of (ι, e, σ) and
                // makes σ · (h − 2^16) negative, which its range check rejects.
                ("block0.feature.h0.beyond", "lookup exp | lookup range"),
                ("block0.feature.h0.e", "lookup exp"),
                ("block0.feature.h5.y", "zero-check block0.feature.h5.div"),
                (
                    "block0.feature.h0.div.rem",
                    "zero-check block0.feature.h0.div",
                ),
                (
                    "block0.feature.out",
                    "zero-check block0.feature.out:rescale",
                ),
                ("block0.norm1.mean", "zero-check block0.norm1.mean"),
                ("block0.norm1.mean.rem", "zero-check block0.norm1.mean"),
                ("block0.norm1.var", "zero-check block0.norm1.var"),
                ("block0.norm1.var.rem", "zero-check block0.norm1.var"),
                ("block0.norm1.exp", "lookup lnpow"),
                ("block0.norm1.pow.a", "lookup lnpow"),
                ("block0.norm1.pow.c", "lookup lnpow"),
                ("block0.norm1.pow.f", "lookup lnpow"),
                ("block0.norm1.mantissa", "zero-check block0.norm1.mantissa"),
                (
                    "block0.norm1.mantissa.rem",
                    "zero-check block0.norm1.mantissa",
                ),
                // r + 1 makes 4^t − r² m negative, which the top limb of its range
                // check rejects.
                ("block0.norm1.rsqrt", "lookup range"),
                ("block0.norm1", "zero-check block0.norm1:rescale"),
                ("block0.norm1.rem", "zero-check block0.norm1:rescale"),
                ("block0.item.q", "lookup exp"),
                ("block0.item.k", "lookup exp"),
                ("block0.item.v", "zero-check block0.item.v:rescale"),
                ("block0.item.v.rem", "zero-check block0.item.v:rescale"),
                ("block0.item.train.h0.max", "lookup exp"),
                ("block0.item.train.h0.exp.rem", "lookup exp"),
                ("block0.item.train.h0.e", "lookup exp"),
                ("block0.item.train.h0.beyond", "lookup exp | lookup range"),
                (
                    "block0.item.train.h3.y",
                    "zero-check block0.item.train.h3.div",
                ),
                (
                    "block0.item.train.h0.div.rem",
                    "zero-check block0.item.train.h0.div",
                ),
                ("block0.item.out", "zero-check block0.item.out:rescale"),
                ("block0.item.out.rem", "zero-check block0.item.out:rescale"),
                ("block0.norm2.var", "zero-check block0.norm2.var"),
                ("block0.mlp.in", "lookup gelu"),
                ("block0.mlp.in.rem", "zero-check block0.mlp.in:rescale"),
                ("block0.mlp.gelu", "lookup gelu"),
                ("block0.mlp.out.rem", "zero-check block0.mlp.out:rescale"),
                ("block0.norm3", "zero-check block0.norm3:rescale"),
                ("block0.norm3.rsqrt", "lookup range"),
            ]),
        ),
        (
            &by_block,
            Chunk::Block(last),
            [
                ("feature.h0.max", "lookup exp"),
                ("feature.h2.e", "lookup exp"),
                ("norm1", "zero-check {b}.norm1:rescale"),
                ("item.k", "zero-check {b}.item.k:rescale"),
                ("item.v.rem", "zero-check {b}.item.v:rescale"),
            ]
            .iter()
            .map(|(n, r)| {
                let b = format!("block{last}");
                (format!("{b}.{n}"), r.replace("{b}", &b))
            })
            .collect(),
        ),
        (
            &by_column,
            Chunk::Pre(0),
            owned(&[
                ("block0.item.q", "zero-check block0.item.q:rescale"),
                ("block0.norm1.var", "zero-check block0.norm1.var"),
            ]),
        ),
        (
            &by_column,
            Chunk::Column(0, 3),
            owned(&[
                ("block0.item.train.c3.max", "lookup exp"),
                ("block0.item.train.c3.e", "lookup exp"),
                ("block0.item.train.c3.exp.rem", "lookup exp"),
                ("block0.item.train.c3.beyond", "lookup exp"),
                (
                    "block0.item.train.c3.y",
                    "zero-check block0.item.train.c3.div",
                ),
                (
                    "block0.item.train.c3.div.rem",
                    "zero-check block0.item.train.c3.div",
                ),
            ]),
        ),
        (
            &by_column,
            Chunk::Post(0),
            owned(&[
                ("block0.item.out", "zero-check block0.item.out:rescale"),
                // The first token's remainder is at the top of its 12 bits, c = 12:
                // one more leaves [0, 2^c), which the range check of 2^c − 1 − ρ, of
                // the 20 bits of `S_MAX`, rejects.
                ("block0.norm2.mantissa.rem", "lookup range20"),
                ("block0.mlp.gelu", "lookup gelu"),
                ("block0.norm3.mean", "zero-check block0.norm3.mean"),
            ]),
        ),
    ];
    let mut failures = Vec::new();
    for (off, chunk, expected) in &cases {
        let (graph, given) = s.chunk(off, *chunk);
        let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        assert_eq!(forge(&graph, &given).values, honest.values);
        s.verdict(off, &graph, *chunk, &honest).unwrap();
        for (name, relation) in expected {
            let bad = forge(
                &graph,
                &given
                    .mutated(name, first_real(&graph, name), F::ONE)
                    .unwrap(),
            );
            let result = s.verdict(off, &graph, *chunk, &bad);
            if !rejected_at(&result, relation) {
                failures.push(format!(
                    "{chunk:?} {name}: expected {relation}, got {result:?}"
                ));
            }
        }
        if *chunk != Chunk::Block(0) {
            continue;
        }
        // A limb, changed below the top of its range, fails its recomposition only,
        // and a multiplicity its instance.
        let limb = graph
            .nodes
            .iter()
            .find(|n| matches!(n.kind, Kind::Limb { .. }))
            .unwrap();
        let Kind::Limb { of, check, k } = limb.kind else {
            unreachable!()
        };
        let top = (1u64 << check.width(k)) - 1;
        let mask = limb.layout.mask_table::<F>();
        let index = (0..mask.len())
            .find(|&x| {
                !mask[x].is_zero() && honest.values[&limb.name].at(x).as_canonical_u64() < top
            })
            .unwrap();
        let bad = forge(&graph, &honest.mutated(&limb.name, index, F::ONE).unwrap());
        let result = s.verdict(off, &graph, *chunk, &bad);
        let relation = format!("zero-check {}:recompose", graph.nodes[of].name);
        if !rejected_at(&result, &relation) {
            failures.push(format!(
                "{}: expected {relation}, got {result:?}",
                limb.name
            ));
        }
        let mult = graph
            .nodes
            .iter()
            .find(|n| matches!(n.kind, Kind::Multiplicity { .. }) && n.name.starts_with("exp"))
            .unwrap();
        let bad = honest.mutated(&mult.name, 0, F::ONE).unwrap();
        let result = s.verdict(off, &graph, *chunk, &bad);
        if !rejected_at(&result, "lookup exp") {
            failures.push(format!(
                "{}: expected lookup exp, got {result:?}",
                mult.name
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A forgery the lookups cannot see, in the item attention batched over the
/// columns: the maximum of one row raised by one and every exponential remainder of
/// the row with it. Only the vanishing product rejects it.
#[test]
#[ignore]
fn vanishing_product_binds_the_maximum() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let off = s.offline(Cut::Block);
    let chunk = Chunk::Block(0);
    let (graph, given) = s.chunk(&off, chunk);
    let site = "block0.item.train.h2";
    let (max, rem) = (format!("{site}.max"), format!("{site}.exp.rem"));
    let rows = graph.node(&max).unwrap().layout.clone();
    let pairs = graph.node(&rem).unwrap().layout.clone();
    let real = pairs.real_sizes();
    let rho = given.values[&rem].to_vec();
    let (c, i) = (0..real[0])
        .flat_map(|c| (0..real[1]).map(move |i| (c, i)))
        .find(|&(c, i)| {
            (0..real[2]).all(|j| rho[pairs.flat_index(&[c, i, j])].as_canonical_u64() < 127)
        })
        .expect("a row whose remainders all have room");
    let mut bad = given
        .mutated(&max, rows.flat_index(&[c, i]), F::ONE)
        .unwrap();
    for j in 0..real[2] {
        bad = bad
            .mutated(&rem, pairs.flat_index(&[c, i, j]), F::ONE)
            .unwrap();
    }
    let result = s.verdict(&off, &graph, chunk, &forge(&graph, &bad));
    assert!(
        rejected_at(&result, &format!("product {site}.max")),
        "{result:?}"
    );
}

/// The statement binds the chunks, the boundaries, the cache and the inputs. A
/// boundary which its producer does not compute is rejected at the producer's
/// zero-check, and one which a chunk reads otherwise than committed at its
/// opening; a chunk dropped, repeated, moved or replayed in another place is
/// rejected; a cache entry which is not the image of the inputs is rejected at the
/// zero-check of its block, an entry of the last block off the target column too;
/// an input outside its clamp is rejected at its range check; and the digests of
/// `com_W` and `com_X` must be the trusted ones.
#[test]
#[ignore]
fn statement_binding() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let (proof, off, _) = offline::prove(
        &pcs,
        &s.params,
        &s.com_w,
        &s.com_x,
        &s.run,
        Cut::Block,
        &settings,
    )
    .unwrap();
    let trusted = s.trusted();
    offline::verify(
        &pcs,
        &s.params,
        &trusted,
        &settings,
        Some(Cut::Block),
        &proof,
    )
    .unwrap();

    // The chunks: each once, in the order of the cut.
    let verdict = |p: &offline::OfflineProofOf<TrivialPcs>| {
        offline::verify(&pcs, &s.params, &trusted, &settings, None, p)
    };
    let mut other = proof.clone();
    other.chunks.remove(3);
    assert!(matches!(verdict(&other), Err(TabpfnError::Statement(_))));
    let mut other = proof.clone();
    other.chunks[3] = other.chunks[2].clone();
    assert!(matches!(verdict(&other), Err(TabpfnError::Statement(_))));
    let mut other = proof.clone();
    other.chunks.swap(2, 3);
    assert!(matches!(verdict(&other), Err(TabpfnError::Statement(_))));
    let mut other = proof.clone();
    other.chunks[3].1 = proof.chunks[2].1.clone();
    assert!(matches!(verdict(&other), Err(TabpfnError::Gkr(_))));
    // A chunk of another cut, against this statement.
    let statement = statement_of(&s.params, &trusted, &off).unwrap();
    let refused = statement.verify_chunk(
        &pcs,
        &s.params,
        &settings,
        Chunk::Pre(0),
        &proof.chunks[0].1,
    );
    assert!(
        matches!(refused, Err(TabpfnError::Statement(_))),
        "{refused:?}"
    );

    // A boundary its producer does not compute: the stream after block 0 changed, and
    // blocks 1 on run from it, their cache and boundaries committed. Every chunk but
    // block 0 holds; block 0 is rejected at the zero-check which produces the stream.
    let (a, stream) = (&s.params.arch, stream_name(1));
    let mut forged = s.offline(Cut::Block);
    let mut x = forged.tensors[&stream].to_int().unwrap();
    x.data[0] += 1;
    let (mut keys, mut values) = (s.run.cache_keys.clone(), s.run.cache_values.clone());
    let stream_axes = ["row", "column", "lane"];
    forged.tensors.insert(
        stream.clone(),
        Tensor::<F>::from_int(&stream_axes, &x).unwrap(),
    );
    {
        let mut sink = NullSink;
        let mut ops = Ops::new(&s.params, &mut sink).unwrap();
        for i in 1..a.L {
            let (next, k, v) = phase_a_block(&mut ops, i, &x).unwrap();
            (keys[i], values[i]) = (k, v);
            if let Some(next) = next {
                forged.tensors.insert(
                    stream_name(i + 1),
                    Tensor::<F>::from_int(&stream_axes, &next).unwrap(),
                );
                x = next;
            }
        }
    }
    forged.cache = cache_tensor(&keys, &values, s.run.dims.C).unwrap();
    forged.recommit(&pcs, &s.com_w, &s.com_x).unwrap();
    for chunk in [Chunk::Block(1), Chunk::Block(a.L - 1)] {
        let (graph, given) = s.chunk(&forged, chunk);
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        s.verdict(&forged, &graph, chunk, &w).unwrap();
    }
    let (graph, given) = s.chunk(&forged, Chunk::Block(0));
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let result = s.verdict(&forged, &graph, Chunk::Block(0), &w);
    assert!(
        rejected_at(&result, &format!("zero-check {stream}")),
        "{result:?}"
    );
    // Block 1 of the forger against the honest commitments: every relation holds and
    // the boundaries and the cache it reads and produces fail their openings.
    let (graph, given) = s.chunk(&forged, Chunk::Block(1));
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let result = s.verdict(&off, &graph, Chunk::Block(1), &w);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(_)))),
        "{result:?}"
    );

    // A cache which is not the image of the inputs: a key of block 3, and a key of
    // the last block off the target column.
    let last = s.params.arch.L - 1;
    for (block, column) in [(3, 2), (last, 0)] {
        let mut forged = s.offline(Cut::Block);
        let layout = forged.cache.layout().clone();
        let at = layout.flat_index(&[0, block, column, 5, 7]);
        forged.cache.evals_mut()[at] += F::ONE;
        forged.recommit(&pcs, &s.com_w, &s.com_x).unwrap();
        let chunk = Chunk::Block(block);
        let (graph, given) = s.chunk(&forged, chunk);
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        let result = s.verdict(&forged, &graph, chunk, &w);
        assert!(
            rejected_at(&result, &format!("zero-check block{block}.cache.keys")),
            "{result:?}"
        );
    }

    // An input outside its clamp, under a com_X which commits to it.
    let (graph, given) = s.chunk(&off, Chunk::Block(0));
    let mut bad = given.clone();
    let at = first_real(&graph, "in.features");
    let t = bad.values.get_mut("in.features").unwrap();
    t.set(at, t.at(at) + F::from_u64(1 << 20));
    let com_x = Commitments::of(
        &pcs,
        "com_X",
        &[
            (
                "in.features".to_string(),
                bad.values["in.features"].to_tensor(),
            ),
            (
                "in.targets".to_string(),
                bad.values["in.targets"].to_tensor(),
            ),
        ]
        .into(),
    )
    .unwrap();
    let mut forged = s.offline(Cut::Block);
    forged.recommit(&pcs, &s.com_w, &com_x).unwrap();
    let w = forge(&graph, &bad);
    let (p, _) =
        offline::prove_witness(&pcs, &s.com_w, &com_x, &forged, &graph, Chunk::Block(0), &w)
            .unwrap();
    let trusted_x = TrustedTraining::of(&s.com_w, &com_x, train_dims(&s.run));
    let result = statement_of(&s.params, &trusted_x, &forged)
        .unwrap()
        .verify_chunk(&pcs, &s.params, &settings, Chunk::Block(0), &p);
    assert!(rejected_at(&result, "lookup srange"), "{result:?}");

    // The digests.
    let mut wrong = trusted.clone();
    wrong.com_x_digest[0] ^= 1;
    assert!(matches!(
        offline::verify(&pcs, &s.params, &wrong, &settings, None, &proof),
        Err(TabpfnError::Statement(m)) if m.contains("com_X")
    ));
    let mut wrong = trusted.clone();
    wrong.dims.n += 1;
    assert!(matches!(
        offline::verify(&pcs, &s.params, &wrong, &settings, None, &proof),
        Err(TabpfnError::Statement(_))
    ));
    let mut changed = s.params.clone();
    changed.layers.get_mut("block4.mlp.out").unwrap().shift += 1;
    assert!(matches!(
        offline::verify(&pcs, &changed, &trusted, &settings, None, &proof),
        Err(TabpfnError::Statement(m)) if m.contains("com_W")
    ));
}

/// The cut by columns binds its boundaries as the cut by blocks binds the stream: a
/// first LayerNorm's output, a column's queries, keys or values, or a column's
/// attention output, changed and committed, is rejected at the zero-check of its
/// producer. A proof of the last block made under the cut by columns, whose graph is
/// the one of the cut by blocks, is rejected under the statement of the cut by
/// blocks. A padded head of a column's exponentials, which no lookup reads, is
/// rejected at an opening of the padding.
#[test]
#[ignore]
fn column_cut_binding() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let honest = s.offline(Cut::Column);
    for (name, producer) in [
        ("block0.x1", Chunk::Pre(0)),
        ("block0.item.q.c3", Chunk::Pre(0)),
        ("block0.item.k.c3", Chunk::Pre(0)),
        ("block0.item.v.c3", Chunk::Pre(0)),
        ("block0.item.y.c3", Chunk::Column(0, 3)),
    ] {
        let mut forged = s.offline(Cut::Column);
        let mask = forged.tensors[name].layout().mask_table::<F>();
        let at = (0..mask.len()).find(|&x| !mask[x].is_zero()).unwrap();
        forged.tensors.get_mut(name).unwrap().evals_mut()[at] += F::ONE;
        forged.recommit(&pcs, &s.com_w, &s.com_x).unwrap();
        // The honest advice of the producer, with the changed boundary.
        let (graph, mut given) = s.chunk(&honest, producer);
        given.insert(name, forged.tensors[name].clone());
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        let result = s.verdict(&forged, &graph, producer, &w);
        assert!(
            rejected_at(&result, &format!("zero-check {name}")),
            "{name}: {result:?}"
        );
    }

    // The last block replayed from the cut by columns into the cut by blocks.
    let (by_column, by_block) = (s.offline(Cut::Column), s.offline(Cut::Block));
    let last = Chunk::Block(s.params.arch.L - 1);
    let (proof, _) = offline::prove_chunk(
        &pcs, &s.params, &s.com_w, &s.com_x, &by_column, &s.run, last, &settings,
    )
    .unwrap();
    let trusted = s.trusted();
    statement_of(&s.params, &trusted, &by_column)
        .unwrap()
        .verify_chunk(&pcs, &s.params, &settings, last, &proof)
        .unwrap();
    let replayed = statement_of(&s.params, &trusted, &by_block)
        .unwrap()
        .verify_chunk(&pcs, &s.params, &settings, last, &proof);
    assert!(matches!(replayed, Err(TabpfnError::Gkr(_))), "{replayed:?}");

    // A padded head of the exponentials of a column.
    let chunk = Chunk::Column(0, 3);
    let (graph, given) = s.chunk(&by_column, chunk);
    let name = "block0.item.train.c3.e";
    let at = graph.node(name).unwrap().layout.flat_index(&[6, 0, 0]);
    let bad = forge(&graph, &given.mutated(name, at, F::ONE).unwrap());
    let result = s.verdict(&by_column, &graph, chunk, &bad);
    // The row sum of the padded head is then nonzero, and so is the gap S − 1 − ρ of
    // the division there, whose limbs are the first opening to show it; the
    // exponential's own opening shows it too.
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().contains("padded position")),
        "{result:?}"
    );
}

/// The inputs and the cache, beyond `statement_binding`: a target outside its clamp
/// is rejected at its range check, a nonzero padded entry of `com_X` at its opening,
/// and a value of the last block off the target column at the zero-check of the
/// cache's values.
#[test]
#[ignore]
fn inputs_and_cache_are_bound() {
    let Some(s) = setup(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let off = s.offline(Cut::Block);
    let first = Chunk::Block(0);
    let (graph, given) = s.chunk(&off, first);
    let under_com_x = |bad: &Witness| {
        let com_x = Commitments::of(
            &pcs,
            "com_X",
            &[
                (
                    "in.features".to_string(),
                    bad.values["in.features"].to_tensor(),
                ),
                (
                    "in.targets".to_string(),
                    bad.values["in.targets"].to_tensor(),
                ),
            ]
            .into(),
        )
        .unwrap();
        let mut forged = s.offline(Cut::Block);
        forged.recommit(&pcs, &s.com_w, &com_x).unwrap();
        let w = forge(&graph, bad);
        let (p, _) =
            offline::prove_witness(&pcs, &s.com_w, &com_x, &forged, &graph, first, &w).unwrap();
        let trusted = TrustedTraining::of(&s.com_w, &com_x, train_dims(&s.run));
        statement_of(&s.params, &trusted, &forged)
            .unwrap()
            .verify_chunk(&pcs, &s.params, &settings, first, &p)
    };
    let mut bad = given.clone();
    let at = first_real(&graph, "in.targets");
    let t = bad.values.get_mut("in.targets").unwrap();
    t.set(at, t.at(at) + F::from_u64(1 << 17));
    let result = under_com_x(&bad);
    assert!(rejected_at(&result, "lookup srange"), "{result:?}");
    // A padded row of the features.
    let mut bad = given.clone();
    let layout = graph.node("in.features").unwrap().layout.clone();
    let at = layout.flat_index(&[s.run.dims.N, 0, 0]);
    bad.values.get_mut("in.features").unwrap().set(at, F::ONE);
    let result = under_com_x(&bad);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().starts_with("rejected: in.features")),
        "{result:?}"
    );

    // A value of the last block off the target column.
    let last = s.params.arch.L - 1;
    let mut forged = s.offline(Cut::Block);
    let at = forged.cache.layout().flat_index(&[1, last, 0, 5, 7]);
    forged.cache.evals_mut()[at] += F::ONE;
    forged.recommit(&pcs, &s.com_w, &s.com_x).unwrap();
    let chunk = Chunk::Block(last);
    let (graph, given) = s.chunk(&forged, chunk);
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    let result = s.verdict(&forged, &graph, chunk, &w);
    assert!(
        rejected_at(&result, &format!("zero-check block{last}.cache.values")),
        "{result:?}"
    );
}

/// The proof of phase A under WHIR of `cut` on a run, verified, with a query
/// against the `com_KV` it returns when `query`; a value of a chunk's opening and a
/// grinding witness of a WHIR proof, changed, are refused.
fn whole_cut_under_whir(params: &Params, run: &Run, cut: Cut, query: bool) {
    let pcs = WhirPcs::default();
    let settings = Settings::default();
    let com_w = commit_params(&pcs, params).unwrap();
    let com_x = commit_inputs(&pcs, run).unwrap();
    let trusted = TrustedTraining::of(&com_w, &com_x, train_dims(run));
    let start = std::time::Instant::now();
    let (proof, off, _) =
        offline::prove(&pcs, params, &com_w, &com_x, run, cut, &settings).unwrap();
    let size = proof.size(&pcs);
    eprintln!(
        "{} cut by {}: {} chunks in {:.1} s, proofs {} B, of which openings {} B",
        run.name,
        cut.name(),
        proof.chunks.len(),
        start.elapsed().as_secs_f64(),
        size.total(),
        size.openings
    );
    let verdict = |p: &offline::OfflineProofOf<WhirPcs>| {
        offline::verify(&pcs, params, &trusted, &settings, Some(cut), p)
    };
    let digest = verdict(&proof).unwrap_or_else(|e| panic!("{} {cut:?}: {e}", run.name));
    assert_eq!(digest, off.com_kv.digest());
    let last = proof.chunks.len() - 1;
    let mut bad = proof.clone();
    bad.chunks[last].1.openings[0].stacks[0][0].values[0] += EF::ONE;
    assert!(matches!(
        verdict(&bad),
        Err(TabpfnError::Gkr(GkrError::Pcs(_)))
    ));
    let mut bad = proof.clone();
    bad.chunks[0].1.openings[0].proofs[0]
        .whir_mut()
        .final_pow_witness += F::ONE;
    assert!(matches!(
        verdict(&bad),
        Err(TabpfnError::Gkr(GkrError::Pcs(e))) if e.to_string().contains("WHIR")
    ));
    if !query {
        return;
    }
    let (q, qproof, _) = tabpfn::prove(
        &pcs,
        params,
        &com_w,
        &off.com_kv,
        run,
        0,
        &settings,
        &mut new_transcript(b"vtfm-query"),
    )
    .unwrap();
    let t = Trusted {
        com_w: ComW::of(&com_w),
        com_kv: proof.com_kv.clone(),
        com_kv_digest: digest,
    };
    tabpfn::verify(
        &pcs,
        params,
        &t,
        &q,
        &settings,
        &qproof,
        &mut new_transcript(b"vtfm-query"),
    )
    .unwrap();
}

/// Some chunks of a cut under WHIR, each proven and verified against the statement.
fn chunks_under_whir(params: &Params, run: &Run, cut: Cut, chunks: &[Chunk]) {
    let pcs = WhirPcs::default();
    let settings = Settings::default();
    let com_w = commit_params(&pcs, params).unwrap();
    let com_x = commit_inputs(&pcs, run).unwrap();
    let trusted = TrustedTraining::of(&com_w, &com_x, train_dims(run));
    let off = Offline::new(&pcs, params, &com_w, &com_x, run, cut).unwrap();
    let statement = Statement::new(
        &pcs,
        params,
        &trusted,
        cut,
        off.com_kv.commitment(),
        &off.boundaries.by_name(),
    )
    .unwrap();
    for &chunk in chunks {
        let (p, _) =
            offline::prove_chunk(&pcs, params, &com_w, &com_x, &off, run, chunk, &settings)
                .unwrap();
        statement
            .verify_chunk(&pcs, params, &settings, chunk, &p)
            .unwrap_or_else(|e| panic!("{} {chunk:?}: {e}", run.name));
    }
}

/// Phase A under WHIR, within the test budget: the small case uncut and cut by
/// blocks, each followed by a query against the `com_KV` it returns; the four kinds of
/// chunk of the cut by columns, those of block 0 (its first part, a column, the
/// target column and its last part); and block 3 of the run at N = 128.
#[test]
#[ignore]
fn cuts_under_whir() {
    if let Some((params, run)) = load(SMALL) {
        whole_cut_under_whir(&params, &run, Cut::None, true);
        whole_cut_under_whir(&params, &run, Cut::Block, true);
        let c = train_dims(&run).columns();
        chunks_under_whir(
            &params,
            &run,
            Cut::Column,
            &[
                Chunk::Pre(0),
                Chunk::Column(0, 3),
                Chunk::Column(0, c - 1),
                Chunk::Post(0),
            ],
        );
    }
    if let Some((params, run)) = load("cmc_s0_N128") {
        chunks_under_whir(&params, &run, Cut::Block, &[Chunk::Block(3)]);
    }
}

/// The commitments a chunk reads, opened together under WHIR: column 1 of block 0 of
/// the small case under the cut by columns reads the queries, the keys and the values
/// of its column and writes its attention output, the four boundaries of one
/// commitment (`chunk::boundary_group`), with the parts of `com_W` and its advice, and
/// the proof has one opening of all of them and one WHIR proof. A prover which proves
/// column 1 from the four boundaries of column 2, so that every relation of the chunk
/// holds, is refused at the claims on column 1's boundaries in the opening.
#[test]
#[ignore]
fn boundaries_open_together() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = WhirPcs::default();
    let settings = Settings::default();
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_x = commit_inputs(&pcs, &run).unwrap();
    let trusted = TrustedTraining::of(&com_w, &com_x, train_dims(&run));
    let honest = Offline::new(&pcs, &params, &com_w, &com_x, &run, Cut::Column).unwrap();
    assert!(train_dims(&run).columns() > 3);
    let statement = Statement::new(
        &pcs,
        &params,
        &trusted,
        Cut::Column,
        honest.com_kv.commitment(),
        &honest.boundaries.by_name(),
    )
    .unwrap();
    let chunk = Chunk::Column(0, 1);
    let (proof, _) = offline::prove_chunk(
        &pcs, &params, &com_w, &com_x, &honest, &run, chunk, &settings,
    )
    .unwrap();
    statement
        .verify_chunk(&pcs, &params, &settings, chunk, &proof)
        .unwrap();
    assert_eq!(proof.openings.len(), 1);
    let opening = &proof.openings[0];
    eprintln!(
        "column 1 of block 0: {} commitments opened by {} WHIR proof, {} B",
        opening.stacks.len(),
        opening.proofs.len(),
        proof.size(&pcs).openings
    );
    assert!(opening.stacks.len() >= 3);
    assert_eq!(opening.proofs.len(), 1);
    let mut forged = Offline::new(&pcs, &params, &com_w, &com_x, &run, Cut::Column).unwrap();
    for part in ["q", "k", "v", "y"] {
        let other = honest.tensors[&format!("block0.item.{part}.c2")].clone();
        forged
            .tensors
            .insert(format!("block0.item.{part}.c1"), other);
    }
    let (bad, _) = offline::prove_chunk(
        &pcs, &params, &com_w, &com_x, &forged, &run, chunk, &settings,
    )
    .unwrap();
    let result = statement.verify_chunk(&pcs, &params, &settings, chunk, &bad);
    assert!(
        matches!(&result, Err(TabpfnError::Gkr(GkrError::Pcs(e)))
            if e.to_string().contains(".c1: the claim is not the committed")),
        "{result:?}"
    );
}
