//! The preprocessing of milestone M9 (`docs/m9.md`): the statistics and the model
//! inputs of the fixed-point preprocessing, bit for bit with `qtab.intprep`, the
//! preprocessing proof of the one-time phase, and the query from its raw row. The
//! bit-exactness and the relations of the small case run in `cargo test`; the proofs,
//! the chain from the raw training rows to a query, the binding of the raw row and of
//! the statistics and the mutation of every class of advice are `#[ignore]` and run
//! with `cargo test --release --test prep -- --ignored`.

use std::path::Path;

use p3_field::PrimeCharacteristicRing;
use zktfm::gkr::{CostSheet, GkrError, Graph, Witness, complete, evaluate};
use zktfm::model::export::export_dir_v2p;
use zktfm::model::{IntTensor, Params, Run};
use zktfm::pcs::{Digest, TrivialPcs, WhirPcs};
use zktfm::poly::{EF, Evals, F, embed, unembed};
use zktfm::sumcheck::{Transcript, new_transcript};
use zktfm::tabpfn::chunk::Cut;
use zktfm::tabpfn::chunk_advice::train_dims;
use zktfm::tabpfn::offline::{self, TrustedTraining};
use zktfm::tabpfn::prep::{
    self, PrepCommitments, RawRows, Schema, Stats, TrustedRaw, TrustedStats,
};
use zktfm::tabpfn::{
    self, ComW, Commitments, Query, Settings, TabpfnError, Trusted, cache_tensor, commit_cache,
    commit_params, row_witness,
};

mod common;
use common::{first_real, forge, holds};

const SMALL: &str = "small_segment_N40";
/// The runs of the v2p exports at N = 128: cmc and PhishingWebsites of the grid, and
/// adult, whose rows have missing values.
const N128: [&str; 3] = ["cmc_s0_N128", "PhishingWebsites_s0_N128", "adult_s0_N128"];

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

/// Refused at `relation`.
fn rejected_at(result: &Result<(), TabpfnError>, relation: &str) -> bool {
    matches!(result, Err(TabpfnError::Gkr(GkrError::Rejected(m)))
        if m.starts_with(relation))
}

/// The statistics refitted from the raw training rows and the model inputs derived
/// from the raw rows are the export's, bit for bit, and a changed raw cell or label
/// changes them.
#[test]
fn bit_exact_with_python() {
    for name in [SMALL, N128[0], N128[2]] {
        let Some((params, mut run)) = load(name) else {
            return;
        };
        prep::check_run(&params, &run).unwrap_or_else(|e| panic!("{name}: {e}"));
        let schema = Schema::of_run(&params, &run).unwrap();
        assert_eq!(schema.groups(), run.dims.G);
        let p = run.prep.as_mut().unwrap();
        let k = p.train_codes.data.iter().position(|&c| c == 0).unwrap();
        p.train_values.data[k] += 1 << 12;
        assert!(prep::check_run(&params, &run).is_err(), "{name}");
    }
    // adult has missing cells, imputed in the training rows and flagged in the test rows.
    let Some((_, run)) = load(N128[2]) else {
        return;
    };
    let p = run.prep.as_ref().unwrap();
    assert!(p.train_codes.data.contains(&-2) && p.test_codes.data.contains(&-2));
}

/// The preprocessing graph of the small case and the query graph of its first raw
/// row without their proofs: the advice satisfies every relation, checked directly,
/// and the query's logits are the export's.
#[test]
fn small_case_relations() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let settings = Settings::default();
    let dims = train_dims(&run);
    let schema = Schema::of_run(&params, &run).unwrap();
    let graph = prep::prep_graph(&params, dims, &schema, &settings).unwrap();
    let stats = Stats::of_run(&run).unwrap();
    let given = prep::given_witness(&graph, &params, &run, &stats).unwrap();
    let full = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &full).unwrap();

    let query = Query::raw_of_run(&params, &run, 0).unwrap();
    let graph = tabpfn::graph_from(&params, query.dims, true, &settings).unwrap();
    let (given, logits) = row_witness(&graph, &params, &run, 0, &settings.policy).unwrap();
    assert_eq!(logits.data[..], run.logits.data[..params.arch.n_out]);
    let full = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &full).unwrap();
    // The graph of a raw row is that of its model inputs with the preprocessing in
    // front of the embedding.
    let model = tabpfn::graph(&params, query.dims, &settings).unwrap();
    let prep_nodes = graph
        .nodes
        .iter()
        .filter(|n| n.name.starts_with("prep.") || n.name.starts_with("in.") || n.name == "stats")
        .count();
    assert!(graph.nodes.len() > model.nodes.len() && prep_nodes > 0);
}

/// What the verifier of queries checks of a raw row of the small case, whose 17
/// features leave a padding slot: the checks of `RawRows::check`, which the query
/// graph relies on, since it does not mask the padding slot.
#[test]
fn raw_rows_of_the_schema() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let schema = Schema::of_run(&params, &run).unwrap();
    let pad = schema.features();
    assert_eq!(pad, 17);
    assert_eq!(schema.real().data[pad], 0);
    let raw = RawRows::test_row(&run, 0).unwrap();
    raw.check(&schema).unwrap();
    let finite = raw.codes.data.iter().position(|&c| c == 0).unwrap();
    type Change = fn(&mut RawRows, usize, usize);
    let cases: [(&str, Change); 7] = [
        ("a value at the padding slot", |r, _, pad| {
            r.values.data[pad] = 1
        }),
        ("a code at the padding slot", |r, _, pad| {
            r.codes.data[pad] = -2
        }),
        ("a code of 3", |r, f, _| r.codes.data[f] = 3),
        ("a value at a missing cell", |r, f, _| {
            r.codes.data[f] = -2;
            r.values.data[f] = 5;
        }),
        ("a value of 2^39", |r, f, _| r.values.data[f] = 1 << 39),
        ("a value of −2^39 − 1", |r, f, _| {
            r.values.data[f] = -(1 << 39) - 1
        }),
        ("a row of another shape", |r, _, _| {
            r.values = IntTensor::new(vec![r.values.len() / 2 - 1, 2], vec![0; r.values.len() - 2]);
        }),
    ];
    for (what, change) in cases {
        let mut r = raw.clone();
        change(&mut r, finite, pad);
        assert!(
            matches!(r.check(&schema), Err(TabpfnError::Statement(_))),
            "{what}"
        );
    }
    let mut r = raw.clone();
    r.values.data[finite] = -(1 << 39);
    r.check(&schema).unwrap();
}

/// The bound on N: the preprocessing graph, and so its verifier, refuses more
/// training rows than the widths of its checks hold for.
#[test]
fn training_rows_are_bounded() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let schema = Schema::of_run(&params, &run).unwrap();
    let settings = Settings::default();
    let g = run.dims.G;
    let at = |n: usize| {
        prep::prep_graph(
            &params,
            zktfm::tabpfn::QueryDims { n, g },
            &schema,
            &settings,
        )
    };
    // Above GRID_ROWS the grid is one bit coarser and the divisor one bit narrower.
    for n in [2, prep::GRID_ROWS, prep::GRID_ROWS + 1, prep::MAX_ROWS] {
        assert!(at(n).is_ok(), "{n}");
    }
    for n in [1, prep::MAX_ROWS + 1, 10_000] {
        assert!(matches!(at(n), Err(TabpfnError::Statement(_))), "{n}");
    }
    // The verifier builds the graph of the sizes it trusts before reading the proof.
    let pcs = TrivialPcs;
    let com_r = prep::commit_raw(&pcs, &params, &run).unwrap();
    let (proof, _, _) = prep::prove(&pcs, &params, &com_r, &run, &settings).unwrap();
    let dims = zktfm::tabpfn::QueryDims {
        n: prep::MAX_ROWS + 1,
        g,
    };
    let trusted = TrustedRaw {
        com_r: com_r.commitment().clone(),
        com_r_digest: prep::com_r_digest(&schema, dims, com_r.commitment()).unwrap(),
        dims,
        schema,
    };
    let result = prep::verify(&pcs, &params, &trusted, &settings, &proof).map(|_| ());
    assert!(matches!(result, Err(TabpfnError::Statement(m)) if m.contains("training rows")));
}

struct Chain {
    params: Params,
    run: Run,
    com_w: Commitments<TrivialPcs>,
    com_r: Commitments<TrivialPcs>,
    schema: Schema,
}

impl Chain {
    fn new(name: &str) -> Option<Self> {
        let (params, run) = load(name)?;
        let pcs = TrivialPcs;
        Some(Self {
            com_w: commit_params(&pcs, &params).unwrap(),
            com_r: prep::commit_raw(&pcs, &params, &run).unwrap(),
            schema: Schema::of_run(&params, &run).unwrap(),
            params,
            run,
        })
    }

    fn trusted_raw(&self) -> TrustedRaw<Vec<Digest>> {
        TrustedRaw::of(&self.com_r, train_dims(&self.run), self.schema.clone())
    }

    /// The verdict on a proof of the preprocessing graph's witness against the
    /// prover's commitments `com`.
    fn prep_verdict(
        &self,
        graph: &Graph,
        com: &PrepCommitments<TrivialPcs>,
        witness: &Witness,
    ) -> Result<prep::Accepted<Vec<Digest>>, TabpfnError> {
        let pcs = TrivialPcs;
        let (proof, _) = prep::prove_witness(&pcs, &self.com_r, com, graph, witness)?;
        prep::verify(
            &pcs,
            &self.params,
            &self.trusted_raw(),
            &Settings::default(),
            &proof,
        )
    }
}

/// The one-time phase and a query of the small case from the raw rows: the
/// preprocessing proof against the trusted `com_R`, phase A cut by blocks against the
/// `com_X` it outputs, and the first two test rows proven from their raw rows against
/// the `com_KV` and the `com_S` the two verifiers return, under the trivial
/// commitment, then the query again under WHIR.
#[test]
#[ignore]
fn small_case_chain() {
    let Some(ch) = Chain::new(SMALL) else {
        return;
    };
    let (params, run) = (&ch.params, &ch.run);
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let (proof, com, report) = prep::prove(&pcs, params, &ch.com_r, run, &settings).unwrap();
    let accepted = prep::verify(&pcs, params, &ch.trusted_raw(), &settings, &proof).unwrap();
    assert_eq!(accepted.com_x_digest, com.com_x.digest());
    assert_eq!(accepted.stats.digest, com.com_s.digest());
    assert!(report.committed_entries > 0);

    let trusted = TrustedTraining {
        com_w: ComW::of(&ch.com_w),
        com_x: accepted.com_x.clone(),
        com_x_digest: accepted.com_x_digest,
        dims: train_dims(run),
    };
    let (off_proof, off, _) = offline::prove(
        &pcs,
        params,
        &ch.com_w,
        &com.com_x,
        run,
        Cut::Block,
        &settings,
    )
    .unwrap();
    assert!(off.cache_checked);
    let com_kv_digest = offline::verify(
        &pcs,
        params,
        &trusted,
        &settings,
        Some(Cut::Block),
        &off_proof,
    )
    .unwrap();

    let mut tp = new_transcript(b"zktfm-query");
    let (queries, qproof, _) = tabpfn::prove_raw_rows(
        &pcs,
        params,
        &ch.com_w,
        &off.com_kv,
        &com.com_s,
        run,
        &[0, 1],
        &settings,
        &mut tp,
    )
    .unwrap();
    let (trusted, stats) =
        accepted.trusted_queries(ComW::of(&ch.com_w), off_proof.com_kv.clone(), com_kv_digest);
    let mut tv = new_transcript(b"zktfm-query");
    tabpfn::verify_raw_rows(
        &pcs, params, &trusted, &stats, &queries, &settings, &qproof, &mut tv,
    )
    .unwrap();
    assert_eq!(
        Transcript::<F, EF>::sample_ext(&mut tp),
        Transcript::<F, EF>::sample_ext(&mut tv)
    );

    let whir = WhirPcs::default();
    let com_w = commit_params(&whir, params).unwrap();
    let com_kv = commit_cache(
        &whir,
        cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap(),
    )
    .unwrap();
    let com_s = prep::commit_stats(&whir, &ch.schema, train_dims(run), &com.stats).unwrap();
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, qproof, _) = tabpfn::prove_raw_rows(
        &whir,
        params,
        &com_w,
        &com_kv,
        &com_s,
        run,
        &[0],
        &settings,
        &mut tp,
    )
    .unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let stats = TrustedStats::of(&com_s, ch.schema.clone());
    let mut tv = new_transcript(b"zktfm-query");
    tabpfn::verify_raw_rows(
        &whir, params, &trusted, &stats, &queries, &settings, &qproof, &mut tv,
    )
    .unwrap();
}

/// What a verifier of queries checks of a raw row and of `com_S`: a proof of one raw
/// row does not verify for another, a raw row outside the schema is refused before
/// any proof, and `com_S` must be the trusted one, of this schema.
#[test]
#[ignore]
fn raw_row_and_stats_are_bound() {
    let Some((params, run)) = load(N128[2]) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let schema = Schema::of_run(&params, &run).unwrap();
    let dims = train_dims(&run);
    let stats = Stats::of_run(&run).unwrap();
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_kv = commit_cache(
        &pcs,
        cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap(),
    )
    .unwrap();
    let com_s = prep::commit_stats(&pcs, &schema, dims, &stats).unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let trusted_stats = TrustedStats::of(&com_s, schema.clone());
    // A row with a missing cell, so that the imputation is in the proof.
    let row = (0..run.dims.M)
        .find(|&r| RawRows::test_row(&run, r).unwrap().codes.data.contains(&-2))
        .unwrap();
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, proof, _) = tabpfn::prove_raw_rows(
        &pcs,
        &params,
        &com_w,
        &com_kv,
        &com_s,
        &run,
        &[row],
        &settings,
        &mut tp,
    )
    .unwrap();
    let verdict = |q: &Query, s: &TrustedStats<Vec<Digest>>| {
        let mut tv = new_transcript(b"zktfm-query");
        tabpfn::verify_raw_rows(
            &pcs,
            &params,
            &trusted,
            s,
            std::slice::from_ref(q),
            &settings,
            &proof,
            &mut tv,
        )
    };
    verdict(&queries[0], &trusted_stats).unwrap();
    let raw = queries[0].raw.clone().unwrap();
    let finite = raw.codes.data.iter().position(|&c| c == 0).unwrap();
    let missing = raw.codes.data.iter().position(|&c| c == -2).unwrap();
    let with = |f: &dyn Fn(&mut RawRows)| {
        let mut q = queries[0].clone();
        f(q.raw.as_mut().unwrap());
        q
    };
    // Another raw row: a changed value, a missing cell made finite, a finite cell
    // made missing.
    for (what, q) in [
        (
            "a value",
            with(&|r: &mut RawRows| r.values.data[finite] += 1),
        ),
        (
            "a missing cell",
            with(&|r: &mut RawRows| r.codes.data[missing] = 0),
        ),
        (
            "a finite cell",
            with(&|r: &mut RawRows| {
                r.codes.data[finite] = -2;
                r.values.data[finite] = 0;
            }),
        ),
    ] {
        let result = verdict(&q, &trusted_stats);
        assert!(
            matches!(result, Err(TabpfnError::Gkr(_))),
            "{what}: {result:?}"
        );
    }
    // Rows outside the schema; the padding slot is in `raw_rows_of_the_schema`.
    for (what, q) in [
        ("a code", with(&|r: &mut RawRows| r.codes.data[finite] = 3)),
        (
            "a value of a missing cell",
            with(&|r: &mut RawRows| r.values.data[missing] = 5),
        ),
        (
            "a value past 40 bits",
            with(&|r: &mut RawRows| r.values.data[finite] = 1 << 40),
        ),
    ] {
        let result = verdict(&q, &trusted_stats);
        assert!(
            matches!(result, Err(TabpfnError::Statement(_))),
            "{what}: {result:?}"
        );
    }
    // The statistics of another training set, here another schema, and another com_S
    // under the trusted digest.
    let mut other = schema.clone();
    other.exponents[0] += 1;
    let s = TrustedStats {
        schema: other,
        ..trusted_stats.clone()
    };
    assert!(matches!(
        verdict(&queries[0], &s),
        Err(TabpfnError::Statement(_))
    ));
    let mut changed = stats.clone();
    changed.mean.data[0] += 1;
    let com_other = prep::commit_stats(&pcs, &schema, dims, &changed).unwrap();
    let s = TrustedStats {
        com_s: com_other.commitment().clone(),
        ..trusted_stats.clone()
    };
    assert!(matches!(
        verdict(&queries[0], &s),
        Err(TabpfnError::Statement(_))
    ));
    // Against the trusted com_S of changed statistics, the honest proof's opening fails.
    let s = TrustedStats::of(&com_other, schema.clone());
    assert!(matches!(verdict(&queries[0], &s), Err(TabpfnError::Gkr(_))));
}

/// One mutation per class of advice of the preprocessing proof and of a raw query,
/// the limbs and multiplicities forged from it, rejected at the relation expected;
/// and statistics or model inputs committed otherwise than the raw rows give them,
/// rejected at the relation which pins them.
#[test]
#[ignore]
fn mutations_are_rejected() {
    let Some(ch) = Chain::new(SMALL) else {
        return;
    };
    let (params, run) = (&ch.params, &ch.run);
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let dims = train_dims(run);
    let graph = prep::prep_graph(params, dims, &ch.schema, &settings).unwrap();
    let com = PrepCommitments::new(&pcs, params, run).unwrap();
    let given = prep::given_witness(&graph, params, run, &com.stats).unwrap();
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    assert_eq!(forge(&graph, &given).values, honest.values);
    ch.prep_verdict(&graph, &com, &honest).unwrap();
    let mut failures = Vec::new();
    for (name, relation) in [
        ("prep.finite", "lookup indicator"),
        ("prep.impute.rem", "zero-check prep.impute"),
        ("prep.mean.rem", "zero-check prep.mean"),
        ("prep.squares.inv", "zero-check prep.nonconstant"),
        ("prep.div.rem", "zero-check prep.div"),
        ("prep.target.rem", "zero-check prep.target"),
    ] {
        let bad = forge(
            &graph,
            &given
                .mutated(name, first_real(&graph, name), F::ONE)
                .unwrap(),
        );
        let result = ch.prep_verdict(&graph, &com, &bad).map(|_| ());
        if !rejected_at(&result, relation) {
            failures.push(format!("{name}: expected {relation}, got {result:?}"));
        }
    }
    // Statistics other than those of the raw rows, committed under com_S: with the
    // honest remainder, rejected at the relation which pins them; with the remainder
    // moved by one divisor so that the relation holds, rejected at its range check.
    let schema = ch.schema.clone();
    let p = run.prep.as_ref().unwrap();
    let (n, g) = (run.dims.N as i64, run.dims.G);
    let count0 = (0..run.dims.N)
        .filter(|&i| p.train_codes.data[i * g * 2] == 0)
        .count() as i64;
    let d0 = com.stats.divisor.data[0];
    let with_stats = |w: &Witness, stats: &Stats| {
        let mut w = w.clone();
        let layout = graph.node("stats").unwrap().layout.clone();
        let t = stats.tensor().unwrap();
        w.insert(
            "stats",
            zktfm::poly::Tensor::new(layout, t.evals().to_vec()).unwrap(),
        );
        w
    };
    let forged_com =
        |stats: &Stats,
         tensors: Option<&std::collections::BTreeMap<String, zktfm::poly::Tensor<F>>>| {
            PrepCommitments {
                com_x: match tensors {
                    Some(t) => Commitments::of(&pcs, "com_X", t).unwrap(),
                    None => offline::commit_inputs(&pcs, run).unwrap(),
                },
                com_s: prep::commit_stats(&pcs, &schema, dims, stats).unwrap(),
                stats: stats.clone(),
            }
        };
    type Change = fn(&mut Stats);
    type Case = (
        &'static str,
        Change,
        Option<(&'static str, i64)>,
        &'static str,
    );
    let cases: [Case; 10] = [
        (
            "m + 1",
            |s| s.impute.data[0] += 1,
            None,
            "zero-check prep.impute",
        ),
        (
            "m + 1, rem − 2 count",
            |s| s.impute.data[0] += 1,
            Some(("prep.impute.rem", -2 * count0)),
            "lookup range",
        ),
        (
            "m − 1, rem + 2 count",
            |s| s.impute.data[0] -= 1,
            Some(("prep.impute.rem", 2 * count0)),
            "lookup range",
        ),
        (
            "μ + 1",
            |s| s.mean.data[0] += 1,
            None,
            "zero-check prep.mean",
        ),
        (
            "μ + 1, rem − 2N",
            |s| s.mean.data[0] += 1,
            Some(("prep.mean.rem", -2 * n)),
            "lookup range",
        ),
        (
            "μ − 1, rem + 2N",
            |s| s.mean.data[0] -= 1,
            Some(("prep.mean.rem", 2 * n)),
            "lookup range",
        ),
        ("D' + 1", |s| s.divisor.data[0] += 1, None, "lookup range20"),
        (
            "T + 1",
            |s| s.test_target += 1,
            None,
            "zero-check prep.target",
        ),
        (
            "T + 1, rem + N",
            |s| s.test_target += 1,
            Some(("prep.target.rem", n)),
            "lookup range",
        ),
        (
            "T − 1, rem − N",
            |s| s.test_target -= 1,
            Some(("prep.target.rem", -n)),
            "lookup range",
        ),
    ];
    for (what, change, shift, relation) in cases {
        let mut stats = com.stats.clone();
        change(&mut stats);
        let mut bad = with_stats(&given, &stats);
        if let Some((rem, by)) = shift {
            bad = bad
                .mutated(rem, first_real(&graph, rem), embed::<F>(by))
                .unwrap();
        }
        let result = ch
            .prep_verdict(&graph, &forged_com(&stats, None), &forge(&graph, &bad))
            .map(|_| ());
        if !rejected_at(&result, relation) {
            failures.push(format!("{what}: expected {relation}, got {result:?}"));
        }
    }
    // A model input other than the one its raw cell gives, committed under com_X;
    // a value also with its remainder moved by one divisor.
    for (what, at, shift, relation) in [
        ("a value", 0usize, 0i64, "zero-check prep.div"),
        ("a value, rem − 2D'", 0, -2 * d0, "lookup range"),
        ("an indicator", 2, 0, "zero-check prep.indicators"),
    ] {
        let mut bad = given.clone();
        let t = bad.values.get_mut("in.features").unwrap();
        let x = t.layout().flat_index(&[0, 0, at]);
        t.set(x, t.at(x) + F::ONE);
        let mut tensors = zktfm::tabpfn::chunk_advice::input_tensors(run).unwrap();
        tensors.insert("in.features".into(), bad.values["in.features"].to_tensor());
        if shift != 0 {
            let i = first_real(&graph, "prep.div.rem");
            bad = bad.mutated("prep.div.rem", i, embed::<F>(shift)).unwrap();
        }
        let result = ch
            .prep_verdict(
                &graph,
                &forged_com(&com.stats, Some(&tensors)),
                &forge(&graph, &bad),
            )
            .map(|_| ());
        if !rejected_at(&result, relation) {
            failures.push(format!("{what}: expected {relation}, got {result:?}"));
        }
    }

    // The preprocessing of a raw query: each advice of its division and its clamp.
    let com_w = &ch.com_w;
    let com_kv = commit_cache(
        &pcs,
        cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap(),
    )
    .unwrap();
    let com_s = prep::commit_stats(&pcs, &schema, dims, &com.stats).unwrap();
    let trusted = Trusted::of(com_w, &com_kv).unwrap();
    let stats = TrustedStats::of(&com_s, schema.clone());
    let query = Query::raw_of_run(params, run, 0).unwrap();
    let graph = tabpfn::graph_from(params, query.dims, true, &settings).unwrap();
    let (given, _) = row_witness(&graph, params, run, 0, &settings.policy).unwrap();
    let verdict = |w: &Witness, q: &Query| -> Result<(), TabpfnError> {
        let mut tp = new_transcript(b"zktfm-query");
        let (proof, _) =
            tabpfn::prove_raw_witnesses(&pcs, com_w, &com_kv, &com_s, &graph, &[w], &mut tp)?;
        let mut tv = new_transcript(b"zktfm-query");
        tabpfn::verify_raw_rows(
            &pcs,
            params,
            &trusted,
            &stats,
            std::slice::from_ref(q),
            &settings,
            &proof,
            &mut tv,
        )
    };
    let honest = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    verdict(&honest, &query).unwrap();
    for (name, relation) in [
        ("prep.q", "zero-check prep.div"),
        ("prep.div.rem", "zero-check prep.div"),
        ("prep.x", "zero-check prep.clamp"),
        ("prep.over", "zero-check prep.clamp"),
        ("prep.under", "zero-check prep.clamp"),
    ] {
        let bad = forge(
            &graph,
            &given
                .mutated(name, first_real(&graph, name), F::ONE)
                .unwrap(),
        );
        let q = forged_query(&graph, &query, &bad);
        let result = verdict(&bad, &q);
        if !rejected_at(&result, relation) {
            failures.push(format!("query {name}: expected {relation}, got {result:?}"));
        }
    }
    // The quotient moved by one with its remainder by one divisor and the value with
    // it, so that the division and the clamp hold: rejected at the range check of the
    // remainder.
    let d = com.stats.divisor.data[0];
    let i = first_real(&graph, "prep.q");
    for (what, dq) in [
        ("q + 1, rem − 2D', x + 1", 1i64),
        ("q − 1, rem + 2D', x − 1", -1),
    ] {
        let bad = given
            .mutated("prep.q", i, embed::<F>(dq))
            .unwrap()
            .mutated("prep.div.rem", i, embed::<F>(-2 * d * dq))
            .unwrap()
            .mutated("prep.x", i, embed::<F>(dq))
            .unwrap();
        let bad = forge(&graph, &bad);
        let q = forged_query(&graph, &query, &bad);
        let result = verdict(&bad, &q);
        if !rejected_at(&result, "lookup range") {
            failures.push(format!(
                "query {what}: expected lookup range, got {result:?}"
            ));
        }
    }
    // A clamp which takes off more than it must: the value at the top of the range
    // with the excess raised by as much keeps `q = x + over − under`, and the product
    // of the excess with the distance to the top rejects it unless it is at the top.
    let x = first_real(&graph, "prep.x");
    let bad = given
        .mutated("prep.x", x, -F::ONE)
        .unwrap()
        .mutated("prep.over", x, F::ONE)
        .unwrap();
    let bad = forge(&graph, &bad);
    let q = forged_query(&graph, &query, &bad);
    let result = verdict(&bad, &q);
    if !rejected_at(&result, "zero-check prep.over") {
        failures.push(format!(
            "query clamp: expected zero-check prep.over, got {result:?}"
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The forger's own statement: its logits are those its witness implies.
fn forged_query(graph: &Graph, query: &Query, witness: &Witness) -> Query {
    let values = evaluate(graph, &witness.values, false, &mut CostSheet::default()).unwrap();
    let out = &values[graph.outputs[0]];
    let logits: Vec<i64> = out
        .to_tensor()
        .values()
        .into_iter()
        .map(|v| unembed(v).unwrap())
        .collect();
    Query {
        logits: IntTensor::new(vec![logits.len()], logits),
        ..query.clone()
    }
}

/// Labels which are not the class codes `0 .. K − 1`, every class present, which the
/// data owner commits under `com_R`: the honest prover refuses them, and a prover
/// which goes on is rejected, at the count of the missing class, or at the one-hot of
/// a label past the classes.
#[test]
#[ignore]
fn labels_are_the_class_codes() {
    let Some((params, run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let schema = Schema::of_run(&params, &run).unwrap();
    let k = schema.classes as i64;
    let dims = train_dims(&run);
    let graph = prep::prep_graph(&params, dims, &schema, &settings).unwrap();
    for (what, change, relation) in [
        // Every row of the last class relabelled 0.
        ("a missing class", None, "zero-check prep.class.present"),
        // One row labelled K.
        ("a label of K", Some(k), "zero-check prep.class.one"),
    ] {
        let mut bad = run.clone();
        let p = bad.prep.as_mut().unwrap();
        match change {
            None => p
                .labels
                .data
                .iter_mut()
                .filter(|y| **y == k - 1)
                .for_each(|y| *y = 0),
            Some(y) => p.labels.data[0] = y,
        }
        let labels = p.labels.clone();
        for (i, &y) in labels.data.iter().enumerate() {
            bad.train_targets.data[2 * i] = y << 12;
        }
        assert!(
            Stats::fit(&RawRows::train(&bad).unwrap(), &labels, &schema).is_err(),
            "{what}"
        );
        let mut stats = Stats::of_run(&run).unwrap();
        let total: i64 = labels.data.iter().sum();
        stats.test_target = (total + run.dims.N as i64 - 1).div_euclid(run.dims.N as i64);
        let com_r = prep::commit_raw(&pcs, &params, &bad).unwrap();
        let com = PrepCommitments::with_stats(&pcs, &params, &bad, stats.clone()).unwrap();
        let given = prep::given_witness(&graph, &params, &bad, &stats).unwrap();
        let witness = forge(&graph, &given);
        let (proof, _) = prep::prove_witness(&pcs, &com_r, &com, &graph, &witness).unwrap();
        let trusted = TrustedRaw::of(&com_r, dims, schema.clone());
        let result = prep::verify(&pcs, &params, &trusted, &settings, &proof).map(|_| ());
        assert!(rejected_at(&result, relation), "{what}: {result:?}");
    }
}

/// Raw rows whose values clip, one above the range of the input site and one below,
/// proven and verified in one proof: the clamp's excesses are nonzero in the honest
/// witness, and the logits are those the model gives the clamped inputs.
#[test]
#[ignore]
fn clamped_rows() {
    let Some((params, mut run)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let schema = Schema::of_run(&params, &run).unwrap();
    let stats = Stats::of_run(&run).unwrap();
    let (bits, n_out) = (params.clamp_bits["input.features:input"], params.arch.n_out);
    let g = run.dims.G;
    for (row, v) in [(0usize, 1i64 << 38), (1, -(1i64 << 38))] {
        let p = run.prep.as_mut().unwrap();
        let k = (0..2 * g)
            .find(|&k| p.test_codes.data[row * 2 * g + k] == 0)
            .unwrap();
        p.test_values.data[row * 2 * g + k] = v;
        let raw = RawRows::test_row(&run, row).unwrap();
        let one = RawRows {
            values: raw.values.clone().reshape(vec![1, g, 2]),
            codes: raw.codes.clone().reshape(vec![1, g, 2]),
        };
        let f = prep::features(&stats, &one, bits, 12).unwrap();
        let top = 1i64 << (bits - 1);
        assert_eq!(
            f.data[(k / 2) * 4 + k % 2],
            if v > 0 { top - 1 } else { -top }
        );
        run.test_features.data[row * 4 * g..(row + 1) * 4 * g].copy_from_slice(&f.data);
        let mut sink = zktfm::model::NullSink;
        let mut ops = zktfm::model::Ops::new(&params, &mut sink).unwrap();
        let cache = zktfm::model::Cache {
            keys: run.cache_keys.clone(),
            values: run.cache_values.clone(),
        };
        let logits = zktfm::model::phase_b(
            &mut ops,
            &cache,
            &run.test_features.slice(0, row, row + 1),
            &run.test_targets.slice(0, row, row + 1),
        )
        .unwrap();
        run.logits.data[row * n_out..(row + 1) * n_out].copy_from_slice(&logits.data);
    }
    let dims = train_dims(&run);
    let graph = tabpfn::graph_from(&params, dims, true, &settings).unwrap();
    for row in [0, 1] {
        let (given, _) = row_witness(&graph, &params, &run, row, &settings.policy).unwrap();
        let excess = if row == 0 { "prep.over" } else { "prep.under" };
        assert!(
            given.values[excess].to_vec().iter().any(|v| *v != F::ZERO),
            "{excess}"
        );
    }
    let com_w = commit_params(&pcs, &params).unwrap();
    let com_kv = commit_cache(
        &pcs,
        cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C).unwrap(),
    )
    .unwrap();
    let com_s = prep::commit_stats(&pcs, &schema, dims, &stats).unwrap();
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, proof, _) = tabpfn::prove_raw_rows(
        &pcs,
        &params,
        &com_w,
        &com_kv,
        &com_s,
        &run,
        &[0, 1],
        &settings,
        &mut tp,
    )
    .unwrap();
    let trusted = Trusted::of(&com_w, &com_kv).unwrap();
    let mut tv = new_transcript(b"zktfm-query");
    tabpfn::verify_raw_rows(
        &pcs,
        &params,
        &trusted,
        &TrustedStats::of(&com_s, schema),
        &queries,
        &settings,
        &proof,
        &mut tv,
    )
    .unwrap();
}

/// A training set of `n` rows of three features on the parameters of `template`, i.e.
/// of a full group and of a group of one feature: feature `at` is zero on every row
/// but the last, whose cell is `outlier` on the raw grid, and the other features
/// take seven values of a spread of `2^18`. The statistics are fitted and the model
/// inputs derived from the raw rows, the outlying cell clamped as `qtab.intprep`
/// clamps it; one test row at the origin.
fn outlying(params: &Params, template: &Run, n: usize, at: usize, outlier: i64) -> Run {
    let (features, g) = (3usize, 2usize);
    let (bits, frac) = prep::input_format(params).unwrap();
    let mut values = vec![0i64; n * g * 2];
    for i in 0..n {
        for f in 0..features {
            values[i * g * 2 + f] = if f != at {
                ((i + f) % 7) as i64 * (1 << 17) - (3 << 17)
            } else if i == n - 1 {
                outlier
            } else {
                0
            };
        }
    }
    let raw = RawRows {
        values: IntTensor::new(vec![n, g, 2], values),
        codes: IntTensor::new(vec![n, g, 2], vec![0; n * g * 2]),
    };
    let k = template.dims.n_classes;
    let labels = IntTensor::new(vec![n], (0..n).map(|i| (i % k) as i64).collect());
    let schema = Schema {
        exponents: vec![0; features],
        classes: k,
    };
    let stats = Stats::fit(&raw, &labels, &schema).unwrap();
    let test = RawRows {
        values: IntTensor::new(vec![1, g, 2], vec![0; g * 2]),
        codes: IntTensor::new(vec![1, g, 2], vec![0; g * 2]),
    };
    let mut run = template.clone();
    run.name = format!("outlying_N{n}");
    run.dims.N = n;
    run.dims.M = 1;
    run.dims.G = g;
    run.dims.C = g + 1;
    run.train_features = prep::features(&stats, &raw, bits, frac).unwrap();
    run.train_targets = IntTensor::new(
        vec![n, 2],
        labels.data.iter().flat_map(|&y| [y << frac, 0]).collect(),
    );
    run.test_features = prep::features(&stats, &test, bits, frac).unwrap();
    run.test_targets = IntTensor::new(
        vec![1, 2],
        vec![stats.test_target << frac, prep::NAN_CODE << frac],
    );
    run.cache_keys.clear();
    run.cache_values.clear();
    let p = run.prep.as_mut().unwrap();
    p.meta.exponents = schema.exponents.clone();
    p.train_values = raw.values;
    p.train_codes = raw.codes;
    p.labels = labels;
    p.test_values = test.values;
    p.test_codes = test.codes;
    p.impute = stats.impute.clone();
    p.mean = stats.mean.clone();
    p.squares = stats.squares.clone();
    p.divisor = stats.divisor.clone();
    p.test_target = stats.test_target;
    run
}

/// The training sets with a cell beyond the input site, as `(N, feature, outlier,
/// excess)`, the excess their clamp takes off the cell when it is stated: one outlying
/// cell of a feature otherwise constant, of a full group just above the 4,097 rows
/// at which it does not clip and of the lone feature of a group just above its 2,049,
/// at the top and at the bottom of the range; the largest on the grid of a schema, at
/// `MAX_ROWS` rows; and the largest we find on any grid, a divisor of 1 at `MAX_ROWS`
/// rows, whose quotient is `7 · 2^17`, seven eighths of the bound of the clamp.
const OUTLYING: [(usize, usize, i64, i64); 7] = [
    (4100, 0, 1 << 24, 0),
    (4100, 0, -(1 << 24), 0),
    (2052, 2, 1 << 24, 0),
    (2052, 2, -(1 << 24), 0),
    (prep::MAX_ROWS, 2, 1 << 24, 0),
    (prep::MAX_ROWS, 2, 7, (7 << 17) - (1 << 18) + 1),
    (prep::MAX_ROWS, 2, -7, (7 << 17) - (1 << 18)),
];

/// A training cell beyond the input site has a witness (`docs/clamps.md`): the value
/// under `com_X` is the clamp of its quotient, the excess is nonzero at that cell
/// alone and within its range check, and every relation of the preprocessing graph
/// holds, checked directly. One row short of each threshold nothing clips.
#[test]
fn clipping_training_cells_relations() {
    let Some((params, template)) = load(SMALL) else {
        return;
    };
    let settings = Settings::default();
    let bits = params.clamp_bits["input.features:input"];
    let top = 1i64 << (bits - 1);
    for (n, at, outlier, excess) in OUTLYING {
        let run = outlying(&params, &template, n, at, outlier);
        prep::check_run(&params, &run).unwrap();
        let schema = Schema::of_run(&params, &run).unwrap();
        let graph = prep::prep_graph(&params, train_dims(&run), &schema, &settings).unwrap();
        let stats = Stats::of_run(&run).unwrap();
        let given = prep::given_witness(&graph, &params, &run, &stats).unwrap();
        let (name, clamped) = if outlier > 0 {
            ("prep.over", top - 1)
        } else {
            ("prep.under", -top)
        };
        assert_eq!(
            run.train_features.data[(n - 1) * 8 + (at / 2) * 4 + at % 2],
            clamped,
            "N = {n}"
        );
        let layout = &graph.node(name).unwrap().layout;
        let cell = layout.flat_index(&[n - 1, at / 2, at % 2]);
        let taken = unembed(given.values[name].at(cell)).unwrap();
        assert!(
            taken > 0 && taken < 1 << 20,
            "N = {n}: an excess of {taken}"
        );
        if excess != 0 {
            assert_eq!(taken, excess, "N = {n}");
        }
        for other in ["prep.over", "prep.under"] {
            let nonzero = given.values[other]
                .to_vec()
                .iter()
                .filter(|v| **v != F::ZERO)
                .count();
            assert_eq!(nonzero, usize::from(other == name), "N = {n}: {other}");
        }
        let full = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        holds(&graph, &full).unwrap_or_else(|e| panic!("N = {n}: {e}"));
    }
    for (n, at) in [(4097, 0), (2049, 2)] {
        let run = outlying(&params, &template, n, at, 1 << 24);
        let stats = Stats::of_run(&run).unwrap();
        let c = prep::cells(&stats, &RawRows::train(&run).unwrap(), bits).unwrap();
        assert_eq!(c.quotient, c.value, "N = {n}");
    }
}

/// The preprocessing of the training sets of `OUTLYING` proven and verified, and the
/// forgeries of a clamp rejected at the relation each breaks, on the first of them:
/// the value under `com_X` left at its quotient, beyond the input site; a value within
/// the site moved to its top or its bottom with the excess which keeps the quotient;
/// and the quotient of the clipping cell moved by one, with its remainder as it is and
/// moved by one divisor.
#[test]
#[ignore]
fn clipping_training_cells() {
    let Some((params, template)) = load(SMALL) else {
        return;
    };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    for (n, at, outlier, _) in OUTLYING {
        let run = outlying(&params, &template, n, at, outlier);
        let com_r = prep::commit_raw(&pcs, &params, &run).unwrap();
        let (proof, com, _) = prep::prove(&pcs, &params, &com_r, &run, &settings).unwrap();
        let schema = Schema::of_run(&params, &run).unwrap();
        let trusted = TrustedRaw::of(&com_r, train_dims(&run), schema);
        let accepted = prep::verify(&pcs, &params, &trusted, &settings, &proof).unwrap();
        assert_eq!(accepted.com_x_digest, com.com_x.digest(), "N = {n}");
    }
    // The first under WHIR too, and under the limbs of the one-time phase.
    let (n, at, outlier, _) = OUTLYING[0];
    let run = outlying(&params, &template, n, at, outlier);
    let schema = Schema::of_run(&params, &run).unwrap();
    let dims = train_dims(&run);
    let whir = WhirPcs::default();
    let com_r = prep::commit_raw(&whir, &params, &run).unwrap();
    let trusted = TrustedRaw::of(&com_r, dims, schema.clone());
    for settings in [Settings::default(), Settings::one_time()] {
        let (proof, _, _) = prep::prove(&whir, &params, &com_r, &run, &settings).unwrap();
        prep::verify(&whir, &params, &trusted, &settings, &proof).unwrap();
    }

    let com_r = prep::commit_raw(&pcs, &params, &run).unwrap();
    let trusted = TrustedRaw::of(&com_r, dims, schema.clone());
    let graph = prep::prep_graph(&params, dims, &schema, &settings).unwrap();
    let com = PrepCommitments::new(&pcs, &params, &run).unwrap();
    let given = prep::given_witness(&graph, &params, &run, &com.stats).unwrap();
    // The verdict on a witness, against the model inputs it holds committed as com_X.
    let verdict = |w: &Witness| -> Result<(), TabpfnError> {
        let mut tensors = zktfm::tabpfn::chunk_advice::input_tensors(&run).unwrap();
        tensors.insert("in.features".into(), w.values["in.features"].to_tensor());
        let com = PrepCommitments {
            com_x: Commitments::of(&pcs, "com_X", &tensors).unwrap(),
            com_s: prep::commit_stats(&pcs, &schema, dims, &com.stats).unwrap(),
            stats: com.stats.clone(),
        };
        let (proof, _) = prep::prove_witness(&pcs, &com_r, &com, &graph, &forge(&graph, w))?;
        prep::verify(&pcs, &params, &trusted, &settings, &proof).map(|_| ())
    };
    verdict(&given).unwrap();
    let top = 1i64 << (params.clamp_bits["input.features:input"] - 1);
    let cells = &graph.node("prep.over").unwrap().layout;
    let inputs = &graph.node("in.features").unwrap().layout;
    // The clipping cell, and a cell of the same feature within the site.
    let (clip, clip_x) = (
        cells.flat_index(&[n - 1, 0, 0]),
        inputs.flat_index(&[n - 1, 0, 0]),
    );
    let (inside, inside_x) = (cells.flat_index(&[0, 0, 0]), inputs.flat_index(&[0, 0, 0]));
    let over = unembed(given.values["prep.over"].at(clip)).unwrap();
    let q0 = unembed(given.values["in.features"].at(inside_x)).unwrap();
    let d = com.stats.divisor.data[0];
    assert!(over > 0 && q0.abs() < top - 1);
    let moved = |changes: &[(&str, usize, i64)]| {
        let mut w = given.clone();
        for &(name, x, by) in changes {
            w = w.mutated(name, x, embed::<F>(by)).unwrap();
        }
        w
    };
    let mut failures = Vec::new();
    for (what, changes, relation) in [
        (
            "the value left at its quotient",
            vec![("in.features", clip_x, over), ("prep.over", clip, -over)],
            "lookup srange",
        ),
        (
            "a value within the site moved to the top",
            vec![
                ("in.features", inside_x, top - 1 - q0),
                ("prep.under", inside, top - 1 - q0),
            ],
            "zero-check prep.under",
        ),
        (
            "a value within the site moved to the bottom",
            vec![
                ("in.features", inside_x, -top - q0),
                ("prep.over", inside, q0 + top),
            ],
            "zero-check prep.over",
        ),
        (
            "the quotient + 1",
            vec![("prep.over", clip, 1)],
            "zero-check prep.div",
        ),
        (
            "the quotient + 1, rem − 2D'",
            vec![("prep.over", clip, 1), ("prep.div.rem", clip, -2 * d)],
            "lookup range",
        ),
        (
            "the quotient − 1, rem + 2D'",
            vec![("prep.over", clip, -1), ("prep.div.rem", clip, 2 * d)],
            "lookup range",
        ),
    ] {
        let result = verdict(&moved(&changes));
        if !rejected_at(&result, relation) {
            failures.push(format!("{what}: expected {relation}, got {result:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
