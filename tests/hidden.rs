//! Hidden weights, the soundness side (M10a, `docs/m10.md`): the setup proof of the
//! declared widths, the tables the verifier recomputes, the views proof under the
//! hidden layout of `com_W`, and the bounds re-derived from the widths. The fast
//! tests run on the toy model of M4 and on the metadata of the export; the query and
//! the chunk at N = 128 against a published digest and its setup proofs, under the
//! hiding commitment, are `#[ignore]` and run with
//! `cargo test --release --test hidden -- --ignored`.

use std::path::Path;

use p3_field::PrimeCharacteristicRing;
use zktfm::gkr::GkrError;
use zktfm::gkr::toy::{Toy, ToyDims};
use zktfm::model::export::export_dir_v2;
use zktfm::model::{Params, Run};
use zktfm::pcs::{Pcs, TrivialPcs, WhirParams, ZkWhirPcs};
use zktfm::poly::{EF, F};
use zktfm::sumcheck::new_transcript;
use zktfm::tabpfn::chunk::{Chunk, Cut};
use zktfm::tabpfn::chunk_advice::train_dims;
use zktfm::tabpfn::hidden::{
    self, bounds, declare, prove_widths, prove_widths_witness, widths_graph, widths_witness,
    without_weights,
};
use zktfm::tabpfn::offline::{self, Offline, Statement, TrustedTraining, commit_inputs};
use zktfm::tabpfn::setup::{commit_params_as_given, commit_tables};
use zktfm::tabpfn::{
    self, ComW, QueryDims, QueryGraph, Settings, TabpfnError, Trusted, cache_tensor, commit_cache,
    commit_params, prove_views,
};

mod common;
use common::forge;

fn toy_params() -> Params {
    declare(&Toy::new(ToyDims::small()).unwrap().params, 0)
}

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

/// The published setup of hidden weights, accepted by a verifier which holds the
/// metadata and the tables alone: the digest, the views proof and the setup proof.
fn published<P: Pcs<F, EF>>(pcs: &P, params: &Params) -> Result<ComW<P::Commitment>, TabpfnError>
where
    P::Commitment: PartialEq,
{
    let com_w = commit_params(pcs, params)?;
    let views = prove_views(pcs, params, &com_w)?;
    let widths = prove_widths(pcs, params, &com_w)?;
    ComW::verified_hidden(
        pcs,
        &without_weights(params),
        com_w.commitments(),
        com_w.digest(),
        &views,
        &widths,
    )
}

/// The setup of the toy's hidden weights is accepted, under the trivial commitment
/// and the hiding WHIR, by a verifier without the weights; a verifier of the public
/// statement refuses it, and so does a verifier of other declared widths.
#[test]
fn hidden_setup_is_accepted() {
    let params = toy_params();
    published(&TrivialPcs, &params).unwrap();
    // The hiding WHIR at a lower target and grinding, so that the setup proofs are
    // cheap in a debug build; acceptance does not depend on them. The setup at the
    // default parameters is `hidden_query_and_chunk`'s, with `--ignored`.
    let light = WhirParams {
        security_level: 40,
        pow_bits: 4,
        ..WhirParams::default()
    };
    published(&ZkWhirPcs::new(light, [3; 32]), &params).unwrap();
    // The digest binds the widths: one more bit declared is another statement.
    let pcs = TrivialPcs;
    let com_w = commit_params(&pcs, &params).unwrap();
    let views = prove_views(&pcs, &params, &com_w).unwrap();
    let widths = prove_widths(&pcs, &params, &com_w).unwrap();
    let mut wider = params.clone();
    *wider.hidden.as_mut().unwrap().get_mut("mlp.1.w").unwrap() += 1;
    assert!(
        ComW::verified_hidden(
            &pcs,
            &wider,
            com_w.commitments(),
            com_w.digest(),
            &views,
            &widths
        )
        .is_err()
    );
    let public = Params {
        hidden: None,
        ..params.clone()
    };
    assert!(ComW::verified(&pcs, &public, com_w.commitments(), com_w.digest(), &views).is_err());
}

/// A committed parameter outside its declared width: the prover's check refuses it;
/// a setup which commits it anyway, its limbs forged so that only the range check
/// fails, is rejected at that range check.
#[test]
fn a_parameter_outside_its_width_is_rejected() {
    let params = toy_params();
    let mut wide = params.clone();
    let bits = params.hidden.as_ref().unwrap()["attn.v.w"];
    wide.layers.get_mut("attn.v").unwrap().weight.data[3] = 1 << (bits - 1);
    assert!(commit_params(&TrivialPcs, &wide).is_err());
    let pcs = TrivialPcs;
    let com_w = commit_params_as_given(&pcs, &wide).unwrap();
    let graph = widths_graph(&wide, &Settings::default()).unwrap();
    let forged = forge(&graph, &widths_witness(&graph, &wide).unwrap());
    let proof = prove_widths_witness(&pcs, &com_w, &graph, &forged).unwrap();
    let groups = zktfm::tabpfn::setup::com_w_committed(&wide, &com_w.commitments()).unwrap();
    let result = hidden::verify_widths(&pcs, &wide, &groups[0], &com_w.digest(), &proof);
    assert!(
        matches!(&result, Err(TabpfnError::Statement(m))
            if m.contains("lookup srange") || Pcs::<F, EF>::masked(&pcs)),
        "{result:?}"
    );
    // The honest setup's proof does not verify against the forged commitment.
    let honest = commit_params(&pcs, &params).unwrap();
    let proof = prove_widths(&pcs, &params, &honest).unwrap();
    assert!(hidden::verify_widths(&pcs, &wide, &groups[0], &com_w.digest(), &proof).is_err());
}

/// A commitment of the tables other than the one the verifier remakes, i.e. a table
/// changed in one row, is refused, the digest recomputed with it.
#[test]
fn other_tables_are_refused() {
    let params = toy_params();
    let mut changed = params.clone();
    changed.gelu[1] += 1;
    let pcs = TrivialPcs;
    let com_w = commit_params(&pcs, &changed).unwrap();
    assert_ne!(
        com_w.commitments()[1],
        commit_tables(&pcs, &params).unwrap()
    );
    let views = prove_views(&pcs, &changed, &com_w).unwrap();
    let widths = prove_widths(&pcs, &changed, &com_w).unwrap();
    // The digest holds: the metadata bind the tables' sizes, not their values.
    let result = ComW::verified_hidden(
        &pcs,
        &without_weights(&params),
        com_w.commitments(),
        com_w.digest(),
        &views,
        &widths,
    );
    assert!(
        matches!(&result, Err(TabpfnError::Statement(m)) if m.contains("the tables")),
        "{result:?}"
    );
    // The same under the hiding WHIR, whose tables are committed under its public key.
    let pcs = ZkWhirPcs::new(Default::default(), [4; 32]);
    let com_w = commit_params(&pcs, &changed).unwrap();
    assert_ne!(
        com_w.commitments()[1],
        commit_tables(&pcs, &params).unwrap()
    );
    assert_eq!(
        com_w.commitments()[1],
        commit_tables(&pcs, &changed).unwrap()
    );
}

/// The bounds of the exported checkpoint under its own widths: every rescale below the
/// field and the embedding's addition unchecked, as for public weights. Column
/// embeddings declared wider than the other terms of the addition restore its range
/// check in the graph of a query; weights declared too wide for the field are
/// refused when the graph is built.
#[test]
fn bounds_from_the_declared_widths() {
    let Some((params, run)) = load("small_segment_N40") else {
        return;
    };
    let hidden = declare(&params, 0);
    let b = bounds(&hidden).unwrap();
    let widest = b.linear.values().max().unwrap();
    eprintln!("widest rescale 2^{widest}, embedding 2^{}", b.embed);
    assert!(*widest < hidden::FIELD_BITS && !b.restore_embed);
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let s = Settings::default();
    // The range checks of the embedding's addition, its lookup sites.
    let checks = |p: &Params| {
        let g = QueryGraph::build(p, dims, s.policy.clone(), s.limb_bits, s.grouping).unwrap();
        g.sites
            .iter()
            .filter(|site| site.range && site.name.starts_with("embed:"))
            .count()
    };
    let mut wide = hidden.clone();
    wide.hidden
        .as_mut()
        .unwrap()
        .insert("embed.columns".into(), 24);
    assert!(bounds(&wide).unwrap().restore_embed);
    assert_eq!((checks(&hidden), checks(&wide)), (0, 1));
    let mut too_wide = hidden.clone();
    too_wide
        .hidden
        .as_mut()
        .unwrap()
        .insert("block0.mlp.out.w".into(), 40);
    assert!(bounds(&too_wide).is_err());
    assert!(QueryGraph::build(&too_wide, dims, s.policy.clone(), s.limb_bits, s.grouping).is_err());
}

/// The acceptance of M10a: with hidden weights under the hiding WHIR, the setup of
/// the export is published (the digest, the views proof and the setup proof of the
/// widths) and accepted by a verifier without the weights; against it, a query of
/// cmc at N = 128 and block 3 of its phase A cut by blocks verify, and a changed value
/// of the opening of `com_W` in either is refused.
#[test]
#[ignore]
fn hidden_query_and_chunk() {
    let Some((params, run)) = load("cmc_s0_N128") else {
        return;
    };
    let params = declare(&params, 0);
    let verifier_params = without_weights(&params);
    let pcs = ZkWhirPcs::new(Default::default(), [9; 32]);
    let settings = Settings::default();
    let start = std::time::Instant::now();
    let com_w = commit_params(&pcs, &params).unwrap();
    let commit = start.elapsed();
    let start = std::time::Instant::now();
    let views = prove_views(&pcs, &params, &com_w).unwrap();
    let views_time = start.elapsed();
    let start = std::time::Instant::now();
    let widths = prove_widths(&pcs, &params, &com_w).unwrap();
    let widths_time = start.elapsed();
    let start = std::time::Instant::now();
    let trusted_w = ComW::verified_hidden(
        &pcs,
        &verifier_params,
        com_w.commitments(),
        com_w.digest(),
        &views,
        &widths,
    )
    .unwrap();
    eprintln!(
        "setup: com_W {:.2} s, views {:.2} s, widths {:.2} s, {} B, accepted in {:.2} s",
        commit.as_secs_f64(),
        views_time.as_secs_f64(),
        widths_time.as_secs_f64(),
        widths.size(&pcs).total(),
        start.elapsed().as_secs_f64()
    );

    // A query.
    let cache = cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap();
    let com_kv = commit_cache(&pcs, cache).unwrap();
    let (query, proof, _) = tabpfn::prove(
        &pcs,
        &params,
        &com_w,
        &com_kv,
        &run,
        0,
        &settings,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    let trusted = Trusted {
        com_w: trusted_w.clone(),
        com_kv: com_kv.commitment().clone(),
        com_kv_digest: com_kv.digest(),
    };
    let verdict = |p: &zktfm::gkr::ProofOf<ZkWhirPcs>| {
        tabpfn::verify(
            &pcs,
            &verifier_params,
            &trusted,
            &query,
            &settings,
            p,
            &mut new_transcript(b"zktfm-query"),
        )
    };
    verdict(&proof).unwrap();
    eprintln!(
        "query: {} openings, {} B",
        proof.openings.len(),
        proof.size(&pcs).total()
    );
    let mut bad = proof.clone();
    if pcs.masked() {
        bad.zk.as_mut().unwrap().finish.messages[0] += EF::ONE;
        assert!(matches!(
            verdict(&bad),
            Err(TabpfnError::Gkr(GkrError::Rejected(_)))
        ));
    } else {
        bad.openings[0].0[0].values[0] += EF::ONE;
        assert!(matches!(
            verdict(&bad),
            Err(TabpfnError::Gkr(GkrError::Pcs(_)))
        ));
    }

    // Block 3 of phase A.
    let com_x = commit_inputs(&pcs, &run).unwrap();
    let training = TrustedTraining {
        com_w: trusted_w,
        com_x: com_x.commitment().clone(),
        com_x_digest: com_x.digest(),
        dims: train_dims(&run),
    };
    let off = Offline::new(&pcs, &params, &com_w, &com_x, &run, Cut::Block).unwrap();
    let statement = Statement::new(
        &pcs,
        &verifier_params,
        &training,
        Cut::Block,
        off.com_kv.commitment(),
        &off.boundaries.by_name(),
    )
    .unwrap();
    let chunk = Chunk::Block(3);
    let (p, _) =
        offline::prove_chunk(&pcs, &params, &com_w, &com_x, &off, &run, chunk, &settings).unwrap();
    statement
        .verify_chunk(&pcs, &verifier_params, &settings, chunk, &p)
        .unwrap();
    eprintln!(
        "block 3: {} openings, {} B",
        p.openings.len(),
        p.size(&pcs).total()
    );
    let mut bad = p.clone();
    match bad.zk.as_mut() {
        Some(z) => z.finish.messages[0] += EF::ONE,
        None => bad.openings[0].0[0].values[0] += EF::ONE,
    }
    assert!(
        statement
            .verify_chunk(&pcs, &verifier_params, &settings, chunk, &bad)
            .is_err()
    );
}

/// Declared widths outside 1 to 62 bits are refused as statements, by the prover's
/// commitment, the setup graph and the verifier's acceptance alike, and do not panic.
#[test]
fn widths_outside_the_field_are_refused() {
    let toy = Toy::new(ToyDims::small()).unwrap().params;
    let pcs = TrivialPcs;
    let honest = declare(&toy, 0);
    let com_w = commit_params(&pcs, &honest).unwrap();
    let views = prove_views(&pcs, &honest, &com_w).unwrap();
    let widths = prove_widths(&pcs, &honest, &com_w).unwrap();
    for bits in [0u32, 63, 64] {
        let mut p = honest.clone();
        p.hidden
            .as_mut()
            .unwrap()
            .insert("embed.columns".into(), bits);
        let statement = |r: Result<(), TabpfnError>| matches!(r, Err(TabpfnError::Statement(m)) if m.contains("outside 1 to 62"));
        assert!(statement(commit_params(&pcs, &p).map(|_| ())), "{bits}");
        assert!(
            statement(widths_graph(&p, &Settings::default()).map(|_| ())),
            "{bits}"
        );
        let r = ComW::verified_hidden(
            &pcs,
            &without_weights(&p),
            com_w.commitments(),
            com_w.digest(),
            &views,
            &widths,
        );
        assert!(r.is_err(), "{bits}");
    }
    assert!(commit_params(&pcs, &declare(&toy, 63)).is_err());
}

/// The restored range check of the embedding's addition (M10a) at work: column
/// embeddings declared at 24 bits, and one of them raised so that a lane of the
/// embedding of a query's column is `2^19`, beyond its 20-bit clamp, within the
/// declared width. The model, its clamps of the embedding widened, gives the advice,
/// and the cache is the export's. Among the lanes, the first whose public statement,
/// which has no check at the addition, accepts the proof, i.e. whose raise breaks no
/// other relation, is taken; the statement of hidden weights, which restores the
/// check, refuses the same proof at a signed range check of 20 bits.
#[test]
#[ignore]
fn embedding_beyond_its_clamp() {
    use zktfm::model::{Cache, NullSink, Ops, phase_b};
    use zktfm::tabpfn::{Query, cache_tensor, commit_cache, row_witness};
    let Some((params, run)) = load("small_segment_N40") else {
        return;
    };
    let settings = Settings::default();
    let row = 0;
    let query = Query::of_run(&params, &run, row).unwrap();
    let features = zktfm::model::IntTensor::new(
        [vec![1], query.features.shape.clone()].concat(),
        query.features.data.clone(),
    );
    let targets = zktfm::model::IntTensor::new(vec![1, 2], query.targets.data.clone());
    let mut sink = NullSink;
    let mut ops = Ops::new(&params, &mut sink).unwrap();
    let x = zktfm::model::embed(&mut ops, &features, &targets).unwrap();
    let (e_dim, g) = (params.arch.E, run.dims.G);
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let cache = Cache {
        keys: run.cache_keys.clone(),
        values: run.cache_values.clone(),
    };
    let pcs = TrivialPcs;
    let com_kv = commit_cache(
        &pcs,
        cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap(),
    )
    .unwrap();
    // The proof of the row under `statement`, from the advice of `model`.
    let verdict = |statement: &Params, model: &Params, run_m: &Run| -> Result<(), TabpfnError> {
        let graph = tabpfn::graph(statement, dims, &settings)?;
        let (given, logits) = row_witness(&graph, model, run_m, row, &settings.policy)?;
        let w = forge(&graph, &given);
        let com_w = zktfm::tabpfn::setup::commit_params_as_given(&pcs, statement)?;
        let (proof, _) = tabpfn::prove_witness(
            &pcs,
            &com_w,
            &com_kv,
            &graph,
            &w,
            &mut new_transcript(b"zktfm-query"),
        )?;
        let q = Query {
            logits,
            ..Query::of_run(statement, run_m, row)?
        };
        let trusted = Trusted::of(&com_w, &com_kv)?;
        tabpfn::verify(
            &pcs,
            &verifier_of(statement),
            &trusted,
            &q,
            &settings,
            &proof,
            &mut new_transcript(b"zktfm-query"),
        )
    };
    let mut tried = 0;
    for at in 0..g * e_dim {
        let (column, lane) = (at / e_dim, at % e_dim);
        let mut changed = params.clone();
        changed.column_embeddings.data[column * e_dim + lane] += (1i64 << 19) - x.data[at];
        let mut model = changed.clone();
        for key in [hidden::EMBED_ADD, "input.column_embeddings:input"] {
            model.clamp_bits.insert(key.into(), 40);
        }
        let mut run_m = run.clone();
        run_m.column_embeddings = changed.column_embeddings.slice(0, 0, g);
        let mut ops = Ops::new(&model, &mut sink).unwrap();
        let Ok(logits) = phase_b(&mut ops, &cache, &run.test_features, &run.test_targets) else {
            continue;
        };
        run_m.logits = logits;
        tried += 1;
        if verdict(&changed, &model, &run_m).is_err() {
            continue;
        }
        eprintln!(
            "column {column}, lane {lane}: {} raised to 2^19, after {tried} lanes",
            x.data[at]
        );
        let hidden_w = declare(&changed, 24);
        hidden::check_widths(&hidden_w).unwrap();
        assert!(bounds(&hidden_w).unwrap().restore_embed);
        let refused = verdict(&hidden_w, &model, &run_m);
        assert!(
            matches!(&refused, Err(TabpfnError::Gkr(GkrError::Rejected(m)))
                if m.contains("srange20") || Pcs::<F, EF>::masked(&pcs)),
            "{refused:?}"
        );
        return;
    }
    panic!("no lane of the {tried} tried raises the embedding alone");
}

fn verifier_of(params: &Params) -> Params {
    if params.hidden.is_some() {
        without_weights(params)
    } else {
        params.clone()
    }
}
