//! The one-time phase of TACO on one shard (T3, `docs/t3.md`): the preprocessing of
//! the shard, phase A of the compressor with its last block on every column, its K
//! test rows, and phase A of the predictor from the MLP of `com_Z`, proven chunk by
//! chunk under one statement, and the cache it outputs read by the queries of T2.
//!
//! The small case of the exports has three shards; T3 proves one, so that its tests
//! run the small case's shard 0 as a run of one shard, N = 16 at r = 10% and
//! `N_max` = 16, i.e. K = 2. Its compressor's cache and `Z` are the export's shard 0,
//! and its context, its predictor's cache and its logits are the bit-exact model's of
//! T1 on that shard. The proof of the whole statement and a query against the
//! `com_KV` it outputs run under `cargo test`; the relations of every chunk, checked
//! directly, and the binding tests are `#[ignore]`d.

use std::path::PathBuf;

use rayon::prelude::*;
use std::time::Instant;

use zktfm::gkr::{CostSheet, complete};
use zktfm::model::export::export_dir_taco;
use zktfm::model::taco::{mlp, phase_a_from_stream};
use zktfm::model::taco_export::Defaults;
use zktfm::model::{NullSink, Ops, TacoParams, TacoRun, phase_b};
use zktfm::pcs::TrivialPcs;
use zktfm::sumcheck::new_transcript;
use zktfm::tabpfn::chunk::Cut;
use zktfm::tabpfn::prep::{Schema, commit_raw};
use zktfm::tabpfn::taco::{
    Checkpoint, TrustedCheckpoint, check_inputs, commit_checkpoint, query_run,
};
use zktfm::tabpfn::taco_offline::{self, Cuts, OneTime, TrustedOneTime, predictor_cut, shard_run};
use zktfm::tabpfn::{ComW, Commitments, QueryDims, Settings};

mod common;
use common::holds;

const SMALL_CASE: &str = "small_jm1_N40";

fn exports() -> Option<PathBuf> {
    let dir = export_dir_taco();
    if dir.join("params_g.safetensors").exists() {
        return Some(dir);
    }
    assert!(
        std::env::var_os("ZKTFM_EXPORT_DIR_TACO").is_none(),
        "ZKTFM_EXPORT_DIR_TACO is set but holds no params_g.safetensors"
    );
    eprintln!("no TACO export at {}, skipping", dir.display());
    None
}

/// Shard 0 of a run as a run of one shard: its outputs past the compressor from the
/// model of T1.
fn one_shard(params: &TacoParams, run: &TacoRun) -> TacoRun {
    let mut r = run.clone();
    r.shards.truncate(1);
    let s = &r.shards[0];
    r.name = format!("{} shard 0", run.name);
    r.dims.N = s.meta.n;
    r.dims.K_tot = s.meta.K;
    r.dims.shards = 1;
    let mut sink = NullSink;
    let mut ops = Ops::new(&params.g, &mut sink).unwrap();
    r.context = mlp(&mut ops, &s.z).unwrap();
    let mut sink = NullSink;
    let mut ops = Ops::new(&params.f, &mut sink).unwrap();
    let cache = phase_a_from_stream(&mut ops, &r.context).unwrap();
    r.logits = phase_b(&mut ops, &cache, &r.test_features, &r.test_targets).unwrap();
    r.proba = ops
        .softmax("output", &r.logits.slice(1, 0, r.dims.n_classes))
        .unwrap();
    r.cache_keys = cache.keys;
    r.cache_values = cache.values;
    r
}

/// A run, its checkpoint at its rate and its `com_R`, under the trivial commitment.
struct Setup {
    params: TacoParams,
    run: TacoRun,
    checkpoint: Checkpoint<TrivialPcs>,
    com_r: Commitments<TrivialPcs>,
    dims: QueryDims,
    schema: Schema,
}

fn setup(params: TacoParams, run: TacoRun) -> Setup {
    let pcs = TrivialPcs;
    let rate = Defaults {
        r: run.dims.r,
        n_max: run.dims.N_max,
    };
    let checkpoint = commit_checkpoint(&pcs, &params, &rate).unwrap();
    let view = shard_run(&run, 0).unwrap();
    let com_r = commit_raw(&pcs, &params.g, &view).unwrap();
    let schema = Schema::of_run(&params.g, &view).unwrap();
    let dims = QueryDims {
        n: view.dims.N,
        g: view.dims.G,
    };
    Setup {
        params,
        run,
        checkpoint,
        com_r,
        dims,
        schema,
    }
}

fn small_case() -> Option<Setup> {
    let dir = exports()?;
    let params = TacoParams::load(&dir).unwrap();
    let run = TacoRun::load(&dir.join(format!("run_{SMALL_CASE}.safetensors"))).unwrap();
    let run = one_shard(&params, &run);
    Some(setup(params, run))
}

impl Setup {
    fn trusted(
        &self,
    ) -> TrustedOneTime<<TrivialPcs as zktfm::pcs::Pcs<zktfm::poly::F, zktfm::poly::EF>>::Commitment>
    {
        TrustedOneTime::of(
            &self.checkpoint,
            &self.com_r,
            self.dims,
            self.schema.clone(),
        )
    }

    fn one_time(&self, cuts: Cuts) -> OneTime<TrivialPcs> {
        OneTime::new(
            &TrivialPcs,
            &self.params,
            &self.checkpoint,
            &self.com_r,
            &self.run,
            cuts,
            &Settings::default(),
        )
        .unwrap()
    }
}

/// Every chunk of the one-time phase of the small case's shard 0, cut by blocks and
/// in one chunk, without proofs: the passes give the exported compressor's cache and
/// `Z` and the model's context and cache, and each chunk's advice satisfies every
/// relation of its graph, checked directly.
#[test]
#[ignore]
fn small_case_relations() {
    let Some(s) = small_case() else { return };
    let settings = Settings::default();
    for cuts in [
        Cuts {
            g: Cut::Block,
            f: predictor_cut(s.run.dims.K_tot),
        },
        Cuts {
            g: Cut::None,
            f: Cut::Block,
        },
    ] {
        let one = s.one_time(cuts);
        assert!(
            one.exported.compressor_cache && one.exported.z,
            "{:?}",
            one.exported
        );
        assert!(
            one.exported.context && one.exported.cache,
            "{:?}",
            one.exported
        );
        for c in one.chunks(&s.params) {
            let start = Instant::now();
            let graph = one.graph(&s.params, c, &settings).unwrap();
            let given = one.witness(&s.params, c, &graph, &settings).unwrap();
            let w = complete(&graph, &given, &mut CostSheet::default())
                .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
            holds(&graph, &w).unwrap_or_else(|e| panic!("{}: {e}", c.label()));
            eprintln!(
                "{}: {} nodes, relations hold in {:.2?}",
                c.label(),
                graph.nodes.len(),
                start.elapsed()
            );
        }
    }
}

/// The softmax sites of a chunk's graph which keep their select under wide tables of
/// the exponential of at most 26 bits at every site which fits one: each is a site
/// whose indices, of the bits of the differences of the worst case of its scores less
/// the shift of its network's table, have more than 26 bits, and the table of the
/// select is in the graph exactly when there is one. Returns their number.
fn selects_beyond_wide_tables(params: &TacoParams, c: TacoChunk, graph: &Graph) -> usize {
    let p = match c.net {
        Net::Compressor => &params.g,
        _ => &params.f,
    };
    let shift = p.tables.exp_body.shift;
    let selects: Vec<&str> = graph
        .nodes
        .iter()
        .filter_map(|n| n.name.strip_suffix(".beyond"))
        .collect();
    for name in &selects {
        // `<site>.h<head>` or `<site>.c<column>`, or the site itself.
        let site = match name.rsplit_once('.') {
            Some((site, last))
                if last.len() > 1
                    && last.starts_with(['h', 'c'])
                    && last[1..].chars().all(|d| d.is_ascii_digit()) =>
            {
                site
            }
            _ => name,
        };
        let bits = p.clamp_bits[&format!("{site}:scores")] - 1 - shift;
        assert!(
            bits > 26,
            "{}: {name} keeps its select at {bits} bits",
            c.label()
        );
    }
    assert_eq!(
        graph.table("exp").is_err(),
        selects.is_empty(),
        "{}: the table of the select",
        c.label()
    );
    selects.len()
}

/// The one-time phase of the small case's shard 0 under the settings of
/// `Settings::one_time` with a wide table of the exponential at every softmax site
/// which fits one (`CommitPolicy::wide_exp`), which the sizes of the small case would
/// otherwise leave out: the graph and the advice agree on the wide sites under the
/// shift of each network's table, 11 bits in the compressor and 7 in the predictor, a
/// site keeps its select only when its indices, of the worst case of its scores, have
/// more than the 26 bits of a wide table, as the feature attention of the compressor's
/// block 0 does, every relation of every chunk holds, and the statement is proven and
/// verified, with the `com_KV` of the default settings. A verifier under the default
/// settings rejects it.
#[test]
#[ignore]
fn small_case_wide_exponential() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings {
        policy: zktfm::gkr::CommitPolicy::reduced_quotients().with_wide_exp(26, 64),
        ..Settings::one_time()
    };
    let cuts = Cuts {
        g: Cut::Block,
        f: predictor_cut(s.run.dims.K_tot),
    };
    let one = OneTime::new(
        &pcs,
        &s.params,
        &s.checkpoint,
        &s.com_r,
        &s.run,
        cuts,
        &settings,
    )
    .unwrap();
    let (shift_g, shift_f) = (
        s.params.g.tables.exp_body.shift,
        s.params.f.tables.exp_body.shift,
    );
    assert_ne!(shift_g, shift_f);
    let proven: Vec<_> = one
        .chunks(&s.params)
        .into_par_iter()
        .map(|c| {
            let graph = one.graph(&s.params, c, &settings).unwrap();
            selects_beyond_wide_tables(&s.params, c, &graph);
            let wide = graph
                .sites
                .iter()
                .filter(|site| site.shape.table().starts_with("expw"))
                .count();
            assert!(wide > 0, "{}: no wide site", c.label());
            let given = one.witness(&s.params, c, &graph, &settings).unwrap();
            let w = complete(&graph, &given, &mut CostSheet::default())
                .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
            holds(&graph, &w).unwrap_or_else(|e| panic!("{}: {e}", c.label()));
            let (proof, _) = one
                .prove_witness(&pcs, &s.checkpoint, c, &graph, &w)
                .unwrap();
            (c, proof)
        })
        .collect();
    let proof = one.proof_of(proven);
    let trusted = s.trusted();
    let accepted =
        taco_offline::verify(&pcs, &s.params, &trusted, &settings, Some(cuts), &proof).unwrap();
    assert_eq!(accepted.com_kv_digest, s.one_time(cuts).com_kv.digest());
    let other = taco_offline::verify(
        &pcs,
        &s.params,
        &trusted,
        &Settings::default(),
        Some(cuts),
        &proof,
    );
    assert!(other.is_err());
}

/// The same on an exported run of one shard, cmc at N = 128, where
/// `Settings::one_time` makes no site wide: a block of the compressor, its last block,
/// its test rows and the predictor, every softmax site whose indices have at most 26
/// bits in a wide table. The indices of every pair are within the table of their
/// site, of `2^(score bits − 1 − shift)` rows, which the advice checks, and each
/// chunk is proven and verified.
#[test]
#[ignore]
fn cmc_wide_exponential() {
    let Some(dir) = exports() else { return };
    let params = TacoParams::load(&dir).unwrap();
    let run = TacoRun::load(&dir.join("run_cmc_s0_N128_r1_m4096.safetensors")).unwrap();
    let s = setup(params, run);
    let pcs = TrivialPcs;
    let settings = Settings {
        policy: zktfm::gkr::CommitPolicy::reduced_quotients().with_wide_exp(26, 64),
        ..Settings::one_time()
    };
    let cuts = Cuts {
        g: Cut::Block,
        f: predictor_cut(s.run.dims.K_tot),
    };
    let one = OneTime::new(
        &pcs,
        &s.params,
        &s.checkpoint,
        &s.com_r,
        &s.run,
        cuts,
        &settings,
    )
    .unwrap();
    assert!(one.exported.compressor_cache && one.exported.z && one.exported.cache);
    let trusted: TrustedOneTime<Commitment> = s.trusted();
    let statement =
        OneTimeStatement::new(&pcs, &s.params, &trusted, &settings, &one.proof_of(vec![])).unwrap();
    let blocks = s.params.g.arch.L;
    let chunks = one.chunks(&s.params);
    for c in [
        chunks[3],
        chunks[blocks - 1],
        chunks[blocks],
        chunks[blocks + 1],
    ] {
        let start = Instant::now();
        let graph = one.graph(&s.params, c, &settings).unwrap();
        let selects = selects_beyond_wide_tables(&s.params, c, &graph);
        let tables: std::collections::BTreeSet<&str> = graph
            .sites
            .iter()
            .map(|site| site.shape.table())
            .filter(|t| t.starts_with("expw"))
            .collect();
        assert!(!tables.is_empty(), "{}: no wide site", c.label());
        let given = one.witness(&s.params, c, &graph, &settings).unwrap();
        let w = complete(&graph, &given, &mut CostSheet::default())
            .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
        holds(&graph, &w).unwrap_or_else(|e| panic!("{}: {e}", c.label()));
        let (proof, _) = one
            .prove_witness(&pcs, &s.checkpoint, c, &graph, &w)
            .unwrap();
        statement
            .verify_chunk(&pcs, &s.params, &settings, c, &proof)
            .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
        eprintln!(
            "{}: tables {tables:?}, {selects} selects, proven and verified in {:.2?}",
            c.label(),
            start.elapsed()
        );
    }
}

/// The whole one-time phase of the small case's shard 0, proven and verified: the
/// `com_KV` it outputs is that of the model's cache, and a query of T2 proven against
/// it verifies with the digest the verifier of the one-time phase returns.
#[test]
fn small_case_end_to_end() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    // The compressor cut by blocks, its chunks proven in parallel as the processes
    // of a cluster job would prove them.
    let cuts = Cuts {
        g: Cut::Block,
        f: predictor_cut(s.run.dims.K_tot),
    };
    let start = Instant::now();
    let one = s.one_time(cuts);
    let proven: Vec<_> = one
        .chunks(&s.params)
        .into_par_iter()
        .map(|c| {
            let (p, r) = one
                .prove_chunk(&pcs, &s.params, &s.checkpoint, c, &settings)
                .unwrap();
            ((c, p), r)
        })
        .collect();
    let (chunks, reports): (Vec<_>, Vec<_>) = proven.into_iter().unzip();
    let proof = one.proof_of(chunks);
    let proved = start.elapsed();
    // A chunk is proven from the values of its completion, evaluated once: the proof
    // is that of its complete witness, byte for byte, for the test rows and the
    // predictor.
    let blocks = s.params.g.arch.L;
    for (c, p) in &proof.chunks[blocks..] {
        let graph = one.graph(&s.params, *c, &settings).unwrap();
        let given = one.witness(&s.params, *c, &graph, &settings).unwrap();
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        let (again, _) = one
            .prove_witness(&pcs, &s.checkpoint, *c, &graph, &w)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(p).unwrap(),
            serde_json::to_vec(&again).unwrap(),
            "{}",
            c.label()
        );
    }
    eprintln!(
        "prep {:.2?}, passes {:.2?}, commitments {:.2?}",
        one.prep_report.as_ref().unwrap().prove,
        one.pass,
        one.commit
    );
    for r in &reports {
        eprintln!(
            "{}: advice {:.2?} complete {:.2?} prove {:.2?}, {} committed",
            r.chunk.label(),
            r.advice,
            r.complete,
            r.prove,
            r.committed_entries
        );
    }
    let trusted = s.trusted();
    let accepted =
        taco_offline::verify(&pcs, &s.params, &trusted, &settings, Some(cuts), &proof).unwrap();
    assert_eq!(accepted.com_kv_digest, one.com_kv.digest());
    let cache =
        zktfm::tabpfn::cache_tensor(&s.run.cache_keys, &s.run.cache_values, s.run.dims.C).unwrap();
    let com_kv = zktfm::tabpfn::commit_cache(&pcs, cache).unwrap();
    assert_eq!(accepted.com_kv_digest, com_kv.digest());
    eprintln!(
        "{} chunks proven in {proved:.2?}, verified in {:.2?}",
        proof.chunks.len(),
        start.elapsed() - proved
    );

    // A query of T2 against the proven com_KV.
    let q = check_inputs(&s.params, &s.run).unwrap();
    let view = query_run(&s.run, &q).unwrap();
    let f = &s.params.f;
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, qproof, _) = zktfm::tabpfn::taco::prove_queries(
        &pcs,
        f,
        &s.checkpoint.com_wf,
        &one.com_kv,
        None,
        &view,
        &[0],
        &settings,
        &mut tp,
    )
    .unwrap();
    assert_eq!(
        queries[0].logits.data[..],
        s.run.logits.data[..f.arch.n_out]
    );
    let trusted_q = accepted.trusted_queries(ComW::of(&s.checkpoint.com_wf));
    zktfm::tabpfn::taco::verify_queries(
        &pcs,
        f,
        &TrustedCheckpoint::of(&s.checkpoint),
        &trusted_q,
        None,
        &queries,
        &settings,
        &qproof,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();

    // The same query from its raw row, against the com_Sq the verifier derives from
    // the accepted com_S_0 and shard 0's statistics in the clear; forged statistics
    // are refused before any proof is read.
    let com_sq = zktfm::tabpfn::taco::commit_query_stats(&pcs, &view, &q).unwrap();
    let mut tp = new_transcript(b"zktfm-query");
    let (queries, qproof, _) = zktfm::tabpfn::taco::prove_queries(
        &pcs,
        f,
        &s.checkpoint.com_wf,
        &one.com_kv,
        Some(&com_sq),
        &view,
        &[0],
        &settings,
        &mut tp,
    )
    .unwrap();
    let shard0 = zktfm::tabpfn::prep::Stats {
        test_target: s.run.shards[0].prep.test_target,
        ..q.stats.clone()
    };
    let derived = accepted.query_stats(&pcs, &shard0).unwrap();
    zktfm::tabpfn::taco::verify_queries(
        &pcs,
        f,
        &TrustedCheckpoint::of(&s.checkpoint),
        &trusted_q,
        Some(&derived),
        &queries,
        &settings,
        &qproof,
        &mut new_transcript(b"zktfm-query"),
    )
    .unwrap();
    let mut forged = shard0.clone();
    forged.mean.data[0] += 1;
    assert!(matches!(
        accepted.query_stats(&pcs, &forged),
        Err(TabpfnError::Statement(_))
    ));
}

// -------------------------------------------------------------------------------------
// binding
// -------------------------------------------------------------------------------------

use zktfm::gkr::{GkrError, Graph, Witness};
use zktfm::model::IntTensor;
use zktfm::model::taco::compressor_rows;
use zktfm::tabpfn::chunk::{Chunk, ChunkGraph, Net};
use zktfm::tabpfn::chunk_advice::{Source, net_pass, net_witness};
use zktfm::tabpfn::taco_offline::{OneTimeStatement, Sizes, TacoChunk};
use zktfm::tabpfn::{TabpfnError, commit_cache};

type Commitment = <TrivialPcs as zktfm::pcs::Pcs<zktfm::poly::F, zktfm::poly::EF>>::Commitment;

/// Refused at `relation`.
fn rejected_at(result: &Result<(), TabpfnError>, relation: &str) -> bool {
    matches!(result, Err(TabpfnError::Gkr(GkrError::Rejected(m))) if m.starts_with(relation))
}

impl Setup {
    /// The verdict on a proof of a chunk's witness under `label`, made against the
    /// prover's commitments of `one` and verified against the statement they make.
    fn verdict(
        &self,
        one: &OneTime<TrivialPcs>,
        label: TacoChunk,
        graph: &Graph,
        witness: &Witness,
    ) -> Result<(), TabpfnError> {
        let pcs = TrivialPcs;
        let settings = Settings::default();
        let (proof, _) = one.prove_witness(&pcs, &self.checkpoint, label, graph, witness)?;
        let trusted: TrustedOneTime<Commitment> = self.trusted();
        let statement = OneTimeStatement::new(
            &pcs,
            &self.params,
            &trusted,
            &settings,
            &one.proof_of(Vec::new()),
        )?;
        statement.verify_chunk(&pcs, &self.params, &settings, label, &proof)
    }

    /// The witness of a chunk of `one`, its limbs and multiplicities those a forging
    /// prover derives (`common::forge`), so that only the relations its advice
    /// breaks fail.
    fn forged(&self, one: &OneTime<TrivialPcs>, c: TacoChunk) -> (Graph, Witness) {
        let settings = Settings::default();
        let graph = one.graph(&self.params, c, &settings).unwrap();
        let given = one.witness(&self.params, c, &graph, &settings).unwrap();
        let w = common::forge(&graph, &given);
        (graph, w)
    }

    /// The predictor's pass again from the `Z` of `one`, as a prover which changed it
    /// runs it, and every commitment remade.
    fn rerun_predictor(&self, one: &mut OneTime<TrivialPcs>) {
        let f = &self.params.f;
        let pass = net_pass(
            f,
            Net::Predictor,
            &Source::Context {
                z: &one.z,
                mlp: &self.params.g,
            },
            one.cuts.f,
        )
        .unwrap();
        one.cache_f_tensor =
            zktfm::tabpfn::cache_tensor(&pass.cache.keys, &pass.cache.values, self.run.dims.C)
                .unwrap();
        one.cache_f = pass.cache;
        one.bounds_f = pass.boundaries;
        one.recommit(&TrivialPcs, &self.checkpoint, &self.com_r)
            .unwrap();
    }
}

const CUTS: Cuts = Cuts {
    g: Cut::Block,
    f: Cut::None,
};

fn rows_chunk(one: &OneTime<TrivialPcs>) -> TacoChunk {
    TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Rows(one.sizes.k),
    }
}

/// The compressor's test rows are the shard's last K rows. A prover which copies
/// another row in their place, here training row 0 as test row 0, runs the
/// compressor on it, commits the `Z` it gives and runs the predictor from there: the
/// graph selects the last K rows of `com_X_0`, and the chunk of the test rows is
/// rejected at the embedding of the copied row.
#[test]
#[ignore]
fn test_rows_are_the_last_k() {
    let Some(s) = small_case() else { return };
    let mut one = s.one_time(CUTS);
    let (n, g) = (one.train.0.shape[0], &s.params.g);
    let mut copied = one.test.clone();
    let row = one.train.0.select(0, 0);
    let width = row.len();
    copied.0.data[..width].copy_from_slice(&row.data);
    assert_ne!(copied.0, one.train.0.slice(0, n - one.sizes.k, n));
    let mut sink = NullSink;
    let mut ops = Ops::new(g, &mut sink).unwrap();
    one.z = compressor_rows(&mut ops, &one.cache_g, &copied.0, &copied.1).unwrap();
    s.rerun_predictor(&mut one);
    let c = rows_chunk(&one);
    let settings = Settings::default();
    let graph = one.graph(&s.params, c, &settings).unwrap();
    let given = one
        .witness_of_rows(&s.params, c, &graph, &settings, &copied)
        .unwrap();
    let verdict = s.verdict(&one, c, &graph, &common::forge(&graph, &given));
    assert!(
        rejected_at(&verdict, "zero-check embed.features"),
        "{verdict:?}"
    );
    // The honest test rows against the copied row's Z: rejected where Z is produced.
    let given = one.witness(&s.params, c, &graph, &settings).unwrap();
    let verdict = s.verdict(&one, c, &graph, &common::forge(&graph, &given));
    assert!(rejected_at(&verdict, "zero-check z"), "{verdict:?}");
}

/// K follows from N and r. A run of another K is refused by the prover; a proof of
/// the test rows under another K is refused by the verifier, whose statement has
/// the chunk of K test rows only, and a proof of K + 1 test rows, `com_Z` of K + 1
/// rows committed, is rejected as the chunk of K.
#[test]
#[ignore]
fn wrong_k_is_refused() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let k = Sizes::of(s.dims, s.run.dims.r, s.run.dims.N_max).unwrap().k;
    assert_eq!(k, 2);

    let mut other = s.run.clone();
    other.shards[0].meta.K = k + 1;
    let refused = OneTime::new(
        &pcs,
        &s.params,
        &s.checkpoint,
        &s.com_r,
        &other,
        CUTS,
        &settings,
    );
    assert!(matches!(refused, Err(TabpfnError::Statement(_))));

    let mut one = s.one_time(CUTS);
    let trusted: TrustedOneTime<Commitment> = s.trusted();
    let wrong = TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Rows(k + 1),
    };
    let statement =
        OneTimeStatement::new(&pcs, &s.params, &trusted, &settings, &one.proof_of(vec![])).unwrap();
    let empty = || zktfm::gkr::Proof {
        advice: None,
        steps: vec![],
        openings: vec![],
    };
    let refused = statement.verify_chunk(&pcs, &s.params, &settings, wrong, &empty());
    assert!(
        matches!(refused, Err(TabpfnError::Statement(_))),
        "{refused:?}"
    );
    let chunks: Vec<(TacoChunk, _)> = one
        .chunks(&s.params)
        .into_iter()
        .map(|c| {
            let c = if c.chunk == Chunk::Rows(k) { wrong } else { c };
            (c, empty())
        })
        .collect();
    let refused = taco_offline::verify(
        &pcs,
        &s.params,
        &trusted,
        &settings,
        None,
        &one.proof_of(chunks),
    );
    assert!(
        matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("chunks given")),
        "{refused:?}"
    );

    // K + 1 test rows, the last K + 1, their Z committed and the predictor run from it.
    let n = one.train.0.shape[0];
    let (_, frac) = zktfm::tabpfn::prep::input_format(&s.params.g).unwrap();
    let target = [one.prep.stats.test_target << frac, -2 << frac];
    let test = (
        one.train.0.slice(0, n - k - 1, n),
        IntTensor::new(
            vec![k + 1, 2],
            target.iter().copied().cycle().take(2 * (k + 1)).collect(),
        ),
    );
    let mut sink = NullSink;
    let mut ops = Ops::new(&s.params.g, &mut sink).unwrap();
    one.z = compressor_rows(&mut ops, &one.cache_g, &test.0, &test.1).unwrap();
    s.rerun_predictor(&mut one);
    let sizes = Sizes {
        shard: one.sizes.shard,
        k: k + 1,
    };
    let graph = taco_offline::chunk_graph(&s.params, sizes, CUTS, wrong, &settings).unwrap();
    let given = one
        .witness_of_rows(&s.params, wrong, &graph, &settings, &test)
        .unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    holds(&graph, &w).unwrap();
    let verdict = s.verdict(&one, rows_chunk(&one), &graph, &w);
    assert!(verdict.is_err(), "{verdict:?}");
}

/// `com_Z_0` is the output of the test rows. A `Z` changed by one, the predictor run
/// from it and every commitment remade: the predictor's chunk verifies, and the test
/// rows are rejected at the zero-check which produces `Z`.
#[test]
#[ignore]
fn forged_z_is_rejected_at_its_producer() {
    let Some(s) = small_case() else { return };
    let mut one = s.one_time(CUTS);
    one.z.data[5] += 1;
    s.rerun_predictor(&mut one);
    let settings = Settings::default();
    let f = TacoChunk {
        net: Net::Predictor,
        chunk: Chunk::All,
    };
    let graph = one.graph(&s.params, f, &settings).unwrap();
    let given = one.witness(&s.params, f, &graph, &settings).unwrap();
    let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
    s.verdict(&one, f, &graph, &w).unwrap();
    let (graph, w) = s.forged(&one, rows_chunk(&one));
    let verdict = s.verdict(&one, rows_chunk(&one), &graph, &w);
    assert!(rejected_at(&verdict, "zero-check z"), "{verdict:?}");
}

/// The graphs of the two networks are separate: the proof of the compressor's block 3
/// verifies in its place and is refused as the predictor's block 3 and as the
/// compressor's block 4, and the proof of the predictor's block 0 as the compressor's.
/// The refusals come from the graphs, which differ, not from the chunk's label in the
/// transcript: the test passes with the label removed. A test which depends on the
/// label needs two chunks of one graph, e.g. the same block of two shards, and is T4's.
#[test]
#[ignore]
fn chunk_graphs_are_separate_across_networks() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let cuts = Cuts {
        g: Cut::Block,
        f: Cut::Block,
    };
    let one = s.one_time(cuts);
    let trusted: TrustedOneTime<Commitment> = s.trusted();
    let statement =
        OneTimeStatement::new(&pcs, &s.params, &trusted, &settings, &one.proof_of(vec![])).unwrap();
    let g3 = TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Block(3),
    };
    let (proof, _) = one
        .prove_chunk(&pcs, &s.params, &s.checkpoint, g3, &settings)
        .unwrap();
    statement
        .verify_chunk(&pcs, &s.params, &settings, g3, &proof)
        .unwrap();
    for other in [
        TacoChunk {
            net: Net::Predictor,
            chunk: Chunk::Block(3),
        },
        TacoChunk {
            net: Net::Compressor,
            chunk: Chunk::Block(4),
        },
    ] {
        let refused = statement.verify_chunk(&pcs, &s.params, &settings, other, &proof);
        assert!(
            matches!(refused, Err(TabpfnError::Gkr(_))),
            "{}: {refused:?}",
            other.label()
        );
    }
    // The predictor's block 0, which holds the MLP, against the compressor's.
    let f0 = TacoChunk {
        net: Net::Predictor,
        chunk: Chunk::Block(0),
    };
    let (proof, _) = one
        .prove_chunk(&pcs, &s.params, &s.checkpoint, f0, &settings)
        .unwrap();
    statement
        .verify_chunk(&pcs, &s.params, &settings, f0, &proof)
        .unwrap();
    let g0 = TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Block(0),
    };
    let refused = statement.verify_chunk(&pcs, &s.params, &settings, g0, &proof);
    assert!(matches!(refused, Err(TabpfnError::Gkr(_))), "{refused:?}");
}

/// The compressor's last block keeps every column (Decision 8). A prover whose last
/// block drops the columns other than the target's, as TabPFN v2's does, commits
/// them zero in `com_KVg_0`: the honest chunk of the last block is rejected at the
/// zero-check which binds its keys, and the proof of TabPFN v2's graph of the last
/// block, which pins those columns to zero, is rejected as the compressor's.
#[test]
#[ignore]
fn compressor_last_block_keeps_every_column() {
    let Some(s) = small_case() else { return };
    let settings = Settings::default();
    let g = &s.params.g;
    let (l, c) = (g.arch.L, s.run.dims.C);
    let mut one = s.one_time(CUTS);
    for part in [&mut one.cache_g.keys, &mut one.cache_g.values] {
        let t = &mut part[l - 1];
        let (n, d) = (t.shape[0], t.shape[2]);
        for key in 0..n {
            for col in 0..c - 1 {
                let at = (key * c + col) * d;
                t.data[at..at + d].fill(0);
            }
        }
    }
    one.cache_g_tensor =
        zktfm::tabpfn::cache_tensor(&one.cache_g.keys, &one.cache_g.values, c).unwrap();
    one.recommit(&TrivialPcs, &s.checkpoint, &s.com_r).unwrap();
    let last = TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Block(l - 1),
    };
    let (graph, w) = s.forged(&one, last);
    let verdict = s.verdict(&one, last, &graph, &w);
    let keys = format!("zero-check block{}.cache.keys", l - 1);
    assert!(rejected_at(&verdict, &keys), "{verdict:?}");

    // TabPFN v2's last block on the compressor's weights, which holds the zeros.
    let v2 = ChunkGraph::build_net(
        g,
        None,
        Net::V2,
        one.sizes.shard,
        Chunk::Block(l - 1),
        settings.policy.clone(),
        settings.limb_bits,
        settings.grouping,
    )
    .unwrap();
    let given = net_witness(
        &v2,
        g,
        Net::V2,
        &Source::Train {
            features: &one.train.0,
            targets: &one.train.1,
        },
        Chunk::Block(l - 1),
        &one.bounds_g,
        &one.cache_g_tensor,
        &settings.policy,
    )
    .unwrap();
    let w = complete(&v2, &given, &mut CostSheet::default()).unwrap();
    holds(&v2, &w).unwrap();
    let verdict = s.verdict(&one, last, &v2, &w);
    assert!(verdict.is_err(), "{verdict:?}");
}

/// The statement: the whole one-time phase cut by blocks on both networks and in one
/// chunk on each prove the same `com_KV`; a chunk dropped, repeated or moved, and a
/// verifier which expects other cuts, are refused before any proof is read.
#[test]
#[ignore]
fn small_case_cuts_and_statement() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let trusted: TrustedOneTime<Commitment> = s.trusted();
    let cuts = Cuts {
        g: Cut::Block,
        f: Cut::Block,
    };
    let (proof, one, _) = taco_offline::prove(
        &pcs,
        &s.params,
        &s.checkpoint,
        &s.com_r,
        &s.run,
        cuts,
        &settings,
    )
    .unwrap();
    let accepted =
        taco_offline::verify(&pcs, &s.params, &trusted, &settings, Some(cuts), &proof).unwrap();
    let cache =
        zktfm::tabpfn::cache_tensor(&s.run.cache_keys, &s.run.cache_values, s.run.dims.C).unwrap();
    assert_eq!(
        accepted.com_kv_digest,
        commit_cache(&pcs, cache).unwrap().digest()
    );
    assert_eq!(accepted.com_kv_digest, one.com_kv.digest());
    assert_eq!(proof.chunks.len(), 12 + 1 + 12);
    let verdict = |p: &taco_offline::OneTimeProofOf<TrivialPcs>, expected| {
        taco_offline::verify(&pcs, &s.params, &trusted, &settings, expected, p)
    };
    let refused = verdict(
        &proof,
        Some(Cuts {
            g: Cut::Block,
            f: Cut::None,
        }),
    );
    assert!(matches!(&refused, Err(TabpfnError::Statement(m)) if m.contains("expected")));
    let mut other = proof.clone();
    other.chunks.remove(12);
    assert!(matches!(
        verdict(&other, None),
        Err(TabpfnError::Statement(_))
    ));
    let mut other = proof.clone();
    other.chunks.swap(12, 13);
    assert!(matches!(
        verdict(&other, None),
        Err(TabpfnError::Statement(_))
    ));
    let mut other = proof.clone();
    other.chunks[13].1 = proof.chunks[12].1.clone();
    assert!(matches!(verdict(&other, None), Err(TabpfnError::Gkr(_))));
    // Another prover's commitment to the compressor's cache, with the proof of the
    // honest one: rejected on the statement's digest.
    let mut other = proof.clone();
    other.com_kvg = other.com_kv.clone();
    assert!(verdict(&other, None).is_err());
}

/// A statement prepared once (`OneTime::save`) and read back by provers of one chunk
/// each (`OneTime::load`), both networks cut by blocks: a prover holds `Z` and the
/// caches and boundaries its chunk reads alone, its statement is the one of the
/// passes, and its proof of the chunk is the same bytes, which the verifier accepts.
/// A changed value of `Z`, of a cache or of a boundary the chunk reads, a changed
/// digest or commitment of the statement, and other cuts are refused; a changed value
/// which the chunk does not read is not read.
#[test]
fn small_case_prepared_statement() {
    let Some(s) = small_case() else { return };
    let pcs = TrivialPcs;
    let settings = Settings::default();
    let cuts = Cuts {
        g: Cut::Block,
        f: Cut::Block,
    };
    let one = s.one_time(cuts);
    let dir = std::env::temp_dir().join(format!("zktfm-taco-prepared-{}", std::process::id()));
    one.save(&dir, &s.checkpoint, &s.com_r).unwrap();
    let trusted = s.trusted();
    let published = one.proof_of(Vec::new());
    let statement =
        OneTimeStatement::new(&pcs, &s.params, &trusted, &settings, &published).unwrap();
    let load = |c: TacoChunk, graph: &Graph, cuts: Cuts| {
        OneTime::load(
            &pcs,
            &s.params,
            &s.checkpoint,
            &s.com_r,
            &s.run,
            cuts,
            &dir,
            &[(c.net, graph)],
        )
    };
    let json = |p: &zktfm::gkr::ProofOf<TrivialPcs>| serde_json::to_vec(p).unwrap();
    let chunks = one.chunks(&s.params);
    let blocks = s.params.g.arch.L;
    let (g1, rows, f1) = (chunks[1], chunks[blocks], chunks[blocks + 2]);
    assert_eq!(rows, rows_chunk(&one));
    let all = one.bounds_g.len() + one.bounds_f.len();
    for c in [
        chunks[0],
        g1,
        rows,
        chunks[blocks + 1],
        f1,
        *chunks.last().unwrap(),
    ] {
        let graph = one.graph(&s.params, c, &settings).unwrap();
        let loaded = load(c, &graph, cuts).unwrap();
        assert_eq!(loaded.statement, one.statement);
        assert_eq!(
            serde_json::to_vec(&loaded.proof_of(Vec::new())).unwrap(),
            serde_json::to_vec(&published).unwrap()
        );
        assert_eq!(loaded.com_kv.digest(), one.com_kv.digest());
        let predictor = c.net == Net::Predictor;
        assert_eq!(loaded.com_kvg.groups().is_empty(), predictor);
        assert_eq!(loaded.com_kv.groups().is_empty(), !predictor);
        let bounds = if predictor {
            &one.bounds_f
        } else {
            &one.bounds_g
        };
        let read = graph
            .nodes
            .iter()
            .filter(|n| bounds.contains_key(&n.name))
            .count();
        let held = loaded.bounds_g.len() + loaded.bounds_f.len();
        assert_eq!(held, read, "{}", c.label());
        assert_eq!(
            loaded.com_bounds_g.groups().len() + loaded.com_bounds_f.groups().len(),
            read
        );
        assert!(held < all);
        let (p, _) = loaded
            .prove_chunk(&pcs, &s.params, &s.checkpoint, c, &settings)
            .unwrap();
        let (q, _) = one
            .prove_chunk(&pcs, &s.params, &s.checkpoint, c, &settings)
            .unwrap();
        assert_eq!(json(&p), json(&q), "{}", c.label());
        statement
            .verify_chunk(&pcs, &s.params, &settings, c, &p)
            .unwrap();
    }
    let refused =
        |r: Result<OneTime<TrivialPcs>, TabpfnError>| matches!(r, Err(TabpfnError::Prepared(_)));
    let graph_g1 = one.graph(&s.params, g1, &settings).unwrap();
    let graph_rows = one.graph(&s.params, rows, &settings).unwrap();
    let graph_f1 = one.graph(&s.params, f1, &settings).unwrap();
    // Other cuts.
    for other in [
        Cuts {
            g: Cut::None,
            f: Cut::Block,
        },
        Cuts {
            g: Cut::Block,
            f: Cut::None,
        },
    ] {
        assert!(refused(load(g1, &graph_g1, other)));
    }
    // A changed value of a file the chunk reads, then of one it does not read.
    let change = |file: &str, f: &dyn Fn() -> bool| {
        let path = dir.join(file);
        let kept = std::fs::read(&path).unwrap();
        let mut changed = kept.clone();
        let at = changed.len() - 8;
        changed[at] ^= 1;
        std::fs::write(&path, &changed).unwrap();
        let verdict = f();
        std::fs::write(&path, &kept).unwrap();
        verdict
    };
    for (file, c, graph) in [
        ("z.bin", rows, &graph_rows),
        ("cache-g.bin", rows, &graph_rows),
        ("cache-g.bin", g1, &graph_g1),
        ("g0.stream1.bin", g1, &graph_g1),
        ("cache-f.bin", f1, &graph_f1),
        ("f.stream1.bin", f1, &graph_f1),
    ] {
        assert!(
            change(file, &|| refused(load(c, graph, cuts))),
            "{file} for {}",
            c.label()
        );
    }
    // Block 1 reads the stream into it and the one out of it.
    let last = format!("g0.stream{}.bin", blocks - 1);
    for (file, c, graph) in [
        ("cache-f.bin", g1, &graph_g1),
        ("f.stream1.bin", g1, &graph_g1),
        (last.as_str(), g1, &graph_g1),
        ("cache-g.bin", f1, &graph_f1),
    ] {
        assert!(
            change(file, &|| load(c, graph, cuts).is_ok()),
            "{file} for {}",
            c.label()
        );
    }
    // A changed statement: its digest, the commitment of a boundary, `com_Z`.
    let path = dir.join("statement.json");
    let kept = std::fs::read(&path).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&kept).unwrap();
    let mut digest = value.clone();
    let mut d = digest["statement"].as_str().unwrap().to_string();
    let flipped = if d.ends_with('0') { "1" } else { "0" };
    d.replace_range(d.len() - 1.., flipped);
    digest["statement"] = d.into();
    let mut bound = value.clone();
    bound["published"]["bounds_g"]["stream1"] = value["published"]["bounds_g"]["stream2"].clone();
    let mut com_z = value.clone();
    com_z["published"]["com_z"] = value["published"]["com_kv"].clone();
    for (what, v) in [("digest", digest), ("boundary", bound), ("com_Z", com_z)] {
        std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(refused(load(rows, &graph_rows, cuts)), "{what}");
    }
    std::fs::write(&path, &kept).unwrap();
    load(rows, &graph_rows, cuts).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
