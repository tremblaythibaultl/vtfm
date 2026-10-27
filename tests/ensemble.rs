//! Ensembling (M10a, `docs/m10.md`): members which permute the feature groups and the
//! classes of a training set exported with its raw rows, each a preprocessing proof
//! from the training set's `com_R`, a one-time phase and a query. The tests run the
//! model and the proofs and are `#[ignore]`d, with
//! `cargo test --release --test ensemble -- --ignored`; the combination and the
//! members' checks are unit tests of `tabpfn::ensemble`.

use std::path::Path;

use zktfm::model::export::export_dir_v2p;
use zktfm::model::{Params, Run};
use zktfm::pcs::TrivialPcs;
use zktfm::sumcheck::new_transcript;
use zktfm::tabpfn::chunk::Cut;
use zktfm::tabpfn::chunk_advice::train_dims;
use zktfm::tabpfn::ensemble::{self, Member, member_run, prove_member};
use zktfm::tabpfn::prep::{self, RawRows, Schema, TrustedRaw};
use zktfm::tabpfn::{self, ComW, QueryDims, Settings, TabpfnError, commit_params, offline};

const SMALL: &str = "small_segment_N40";

fn load(run: &str) -> Option<(Params, Run)> {
    let dir = export_dir_v2p();
    let params_path = dir.join("params.safetensors");
    let run_path = dir.join(format!("run_{run}.safetensors"));
    if !Path::new(&params_path).exists() || !Path::new(&run_path).exists() {
        eprintln!("skipping: no v2p export of {run} in {}", dir.display());
        return None;
    }
    let params = Params::load(&params_path).unwrap();
    let run = Run::load(&run_path).unwrap();
    run.check_against(&params).unwrap();
    Some((params, run))
}

/// The identity member is the export: its statistics, its model inputs and targets,
/// its cache and its logits are the exported ones, and its run passes the checks of
/// M9. Another member computes another function, and its run passes them too; a
/// member of another size is refused.
#[test]
#[ignore]
fn identity_member_is_the_export() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let (g, k) = (run.dims.G, run.dims.n_classes);
    let same = member_run(&params, &run, &Member::identity(g, k)).unwrap();
    assert_eq!(same.test_targets.data, run.test_targets.data);
    assert_eq!(same.train_features.data, run.train_features.data);
    assert_eq!(same.logits.data, run.logits.data);
    assert_eq!(same.cache_keys, run.cache_keys);
    prep::check_run(&params, &same).unwrap();
    let other = member_run(&params, &run, &Member::rotation(g, k, 1)).unwrap();
    assert_ne!(other.logits.data, run.logits.data);
    prep::check_run(&params, &other).unwrap();
    // The member's raw rows under com_R are the training set's.
    assert_eq!(
        prep::raw_tensors(&other).unwrap(),
        prep::raw_tensors(&run).unwrap()
    );
    assert!(member_run(&params, &run, &Member::identity(g + 1, k)).is_err());
}

/// Two members of the small case, the identity and a rotation, each proven from the
/// training set's `com_R` under the trivial commitment: the ensemble verifies and
/// combines their logits. Refused: a member's query against statistics other than
/// those its preprocessing proof returns, with another test target code; a member
/// proven under another `com_W`; a member's proofs presented for another member,
/// i.e. a `com_X` which is not the permutation of the training set by the member; and
/// the members' queries swapped.
#[test]
#[ignore]
fn members_from_one_training_set() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let cut = Cut::Block;
    let (g, k) = (run.dims.G, run.dims.n_classes);
    let members = vec![Member::identity(g, k), Member::rotation(g, k, 1)];
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_r = prep::commit_raw(&pcs, &params, &run).unwrap();
    let trusted = TrustedRaw::of(
        &com_r,
        train_dims(&run),
        Schema::of_run(&params, &run).unwrap(),
    );
    let base = RawRows::test_row(&run, 0).unwrap();
    let start = std::time::Instant::now();
    let (mut queries, mut proofs) = (Vec::new(), Vec::new());
    for m in &members {
        let (q, p) =
            prove_member(&pcs, &params, &com_w, &com_r, &run, m, cut, 0, &settings).unwrap();
        queries.push(q);
        proofs.push(p);
    }
    let proving = start.elapsed();
    let trusted_w = ComW::of(&com_w);
    let verdict = |members: &[Member], queries: &[tabpfn::Query], proofs: &[_]| {
        ensemble::verify(
            &pcs, &params, &trusted_w, &trusted, members, cut, &settings, &base, queries, proofs,
        )
    };
    let start = std::time::Instant::now();
    let logits = verdict(&members, &queries, &proofs).unwrap();
    eprintln!(
        "two members: proven in {:.1} s, verified in {:.2} s, logits {logits:?}, label {}",
        proving.as_secs_f64(),
        start.elapsed().as_secs_f64(),
        run.y_test.data[0]
    );

    // Item 1 of the review: another test target code. The member's statistics with
    // the target code raised, committed, and the query proven against them: its
    // preprocessing proof returns the honest com_S, against which the query fails.
    let m = &members[1];
    let mut forged = member_run(&params, &run, m).unwrap();
    let p = forged.prep.as_mut().unwrap();
    p.test_target += 1;
    let stats = prep::Stats::of_run(&forged).unwrap();
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let schema = Schema::of_run(&params, &forged).unwrap();
    let com_s = prep::commit_stats(&pcs, &schema, dims, &stats).unwrap();
    let (_, off_honest) = {
        let r = member_run(&params, &run, m).unwrap();
        let (_, com, _) = prep::prove(&pcs, &params, &com_r, &r, &settings).unwrap();
        let (o, off, _) =
            offline::prove(&pcs, &params, &com_w, &com.com_x, &r, cut, &settings).unwrap();
        (o, off)
    };
    for row in forged.test_targets.data.chunks_mut(2) {
        row[0] += 1 << 12;
    }
    let mut ops_sink = zktfm::model::NullSink;
    let mut ops = zktfm::model::Ops::new(&params, &mut ops_sink).unwrap();
    let cache = zktfm::model::Cache {
        keys: forged.cache_keys.clone(),
        values: forged.cache_values.clone(),
    };
    forged.logits = zktfm::model::phase_b(
        &mut ops,
        &cache,
        &forged.test_features,
        &forged.test_targets,
    )
    .unwrap();
    // `prove_raw_rows` refits the statistics and refuses them; the witness is made
    // from the forged ones directly.
    let graph = tabpfn::graph_from(&params, dims, true, &settings).unwrap();
    let (given, _) = tabpfn::row_witness(&graph, &params, &forged, 0, &settings.policy).unwrap();
    let w = zktfm::gkr::complete(&graph, &given, &mut Default::default()).unwrap();
    let (fproof, _) = tabpfn::prove_raw_witnesses(
        &pcs,
        &com_w,
        &off_honest.com_kv,
        &com_s,
        &graph,
        &[&w],
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    let mut fq = vec![tabpfn::Query::raw_of_run(&params, &forged, 0).unwrap()];
    // The forged statement verifies against its own com_S, so that only the binding
    // of com_S to the preprocessing proof refuses it below.
    let own = prep::TrustedStats::of(&com_s, schema.clone());
    tabpfn::verify_raw_rows(
        &pcs,
        &params,
        &zktfm::tabpfn::Trusted {
            com_w: ComW::of(&com_w),
            com_kv: off_honest.com_kv.commitment().clone(),
            com_kv_digest: off_honest.com_kv.digest(),
        },
        &own,
        &fq,
        &settings,
        &fproof,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    let mut bad_q = queries.clone();
    bad_q[1] = fq.remove(0);
    let mut bad_p = proofs.clone();
    bad_p[1].query = fproof;
    assert_ne!(bad_q[1].logits, queries[1].logits);
    assert!(verdict(&members, &bad_q, &bad_p).is_err());

    // Item 2: a member proven under another com_W.
    let mut changed = params.clone();
    changed.layers.get_mut("block0.item.k").unwrap().weight.data[0] += 1;
    let other_w = commit_params(&pcs, &changed).unwrap();
    let (oq, op) =
        prove_member(&pcs, &changed, &other_w, &com_r, &run, m, cut, 0, &settings).unwrap();
    let (mut bad_q, mut bad_p) = (queries.clone(), proofs.clone());
    bad_q[1] = oq;
    bad_p[1] = op;
    assert!(verdict(&members, &bad_q, &bad_p).is_err());

    // Item 2: the proofs of another member, whose com_X is not the permutation of the
    // training set by this one.
    let third = Member::rotation(g, k, 2);
    let mut others = members.clone();
    others[1] = third;
    let result = verdict(&others, &queries, &proofs);
    assert!(matches!(
        result,
        Err(TabpfnError::Gkr(_)) | Err(TabpfnError::Statement(_))
    ));

    // The members' queries swapped.
    let swapped: Vec<_> = queries.iter().rev().cloned().collect();
    assert!(verdict(&members, &swapped, &proofs).is_err());
}

/// The cost of a member's preprocessing proof against the training set's own, under
/// WHIR, on cmc at N = 128 and PhishingWebsites at N = 1024: the member's order and
/// relabelling add a public wiring of the rows and one product with the one-hot.
#[test]
#[ignore]
fn member_preprocessing_cost() {
    use zktfm::pcs::WhirPcs;
    for name in ["cmc_s0_N128", "PhishingWebsites_s0_N1024"] {
        let Some((params, run)) = load(name) else {
            continue;
        };
        let pcs = WhirPcs::default();
        let settings = Settings::default();
        let (g, k) = (run.dims.G, run.dims.n_classes);
        let com_r = prep::commit_raw(&pcs, &params, &run).unwrap();
        let trusted = TrustedRaw::of(
            &com_r,
            train_dims(&run),
            Schema::of_run(&params, &run).unwrap(),
        );
        let m = Member::rotation(g, k, 1);
        let member = member_run(&params, &run, &m).unwrap();
        for (what, r) in [("training set", &run), ("member", &member)] {
            let start = std::time::Instant::now();
            let (proof, _, report) = prep::prove(&pcs, &params, &com_r, r, &settings).unwrap();
            let prove = start.elapsed();
            let start = std::time::Instant::now();
            if r.prep.as_ref().unwrap().meta.order.is_empty() {
                prep::verify(&pcs, &params, &trusted, &settings, &proof).unwrap();
            } else {
                prep::verify_member(
                    &pcs,
                    &params,
                    &trusted,
                    (&m.groups, &m.classes),
                    &settings,
                    &proof,
                )
                .unwrap();
            }
            eprintln!(
                "{name} {what}: prove {:.2} s (graph prover {:.2} s), verify {:.3} s, {} B, {} nodes, {} committed",
                prove.as_secs_f64(),
                report.prove.as_secs_f64(),
                start.elapsed().as_secs_f64(),
                prep::proof_size(&pcs, &proof).total(),
                report.nodes,
                report.committed_entries
            );
        }
    }
}
