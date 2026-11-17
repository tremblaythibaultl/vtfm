//! TACO in the setup and the online phase (T2, `docs/taco.md` and `docs/t2.md`).
//!
//! *The setup.* A TACO checkpoint is committed as `com_Wg`, the compressor and the
//! MLP, and `com_Wf`, the predictor, each a `com_W` of `setup` whose label binds the
//! part and the checkpoint's name and SHA-256 (`Params::taco`). The checkpoint digest
//! binds the two digests with r and `N_max`. `com_Wg` commits no head: its file has no
//! head layer and no head exponential.
//!
//! *A query.* A query of TACO is a query of TabPFN v2, with `com_Wf` for `com_W`, the
//! predictor's cache of `K_tot` keys for `com_KV` and, from a raw row, `com_Sq` for
//! `com_S`. `query_run` gives the run of these queries in the layout of a v2 `Run`,
//! so that the graph, the advice, the prover and the verifier of `tabpfn` serve
//! unchanged. `com_Sq` is the statistics of shard 0 with the target of a query set to
//! 0, the target of TACO's test row (Decision 6 of `taco.md`); the query graph reads
//! the target from it as it reads `com_S` today. The verifier derives `com_Sq` from the
//! accepted `com_S_0` and the statistics in the clear (`TrustedQueryStats::derive`).
//!
//! `check_inputs` remakes every model input of a run from its raw rows: the statistics
//! of each shard, refitted, its training features and targets, and the query rows
//! under the statistics of `com_Sq`.

use p3_symmetric::CryptographicHasher;

use super::prep::{self, RawRows, Schema, Stats};
use super::setup::{ComW, Commitments, commit_params};
use super::{ProveReport, Query, QueryDims, Result, Settings, TabpfnError};
use crate::gkr::ProofOf;
use crate::hash::ByteHash;
use crate::model::export::{Dims, Prep, TacoPart};
use crate::model::taco_export::Defaults;
use crate::model::{IntTensor, Params, Run, TacoParams, TacoRun};
use crate::pcs::Pcs;
use crate::poly::{EF, F};
use crate::sumcheck::Transcript;

fn statement(message: String) -> TabpfnError {
    TabpfnError::Statement(message)
}

/// The part `part` of a TACO checkpoint, from its parameter file.
fn part<'a>(params: &'a Params, part: &str) -> Result<&'a TacoPart> {
    match &params.taco {
        Some(t) if t.part == part => Ok(t),
        _ => Err(statement(format!(
            "{} is not part {part} of a TACO checkpoint",
            params.config_name
        ))),
    }
}

/// The digest of a TACO checkpoint: its name and SHA-256, the rate r in percent and
/// `N_max`, and the digests of `com_Wg` and `com_Wf`, each field prefixed by its
/// length.
pub fn checkpoint_digest(
    checkpoint: &TacoPart,
    rate: &Defaults,
    com_wg: &[u8; 32],
    com_wf: &[u8; 32],
) -> [u8; 32] {
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    field(b"zktfm TACO checkpoint");
    field(checkpoint.checkpoint.as_bytes());
    field(checkpoint.checkpoint_sha256.as_bytes());
    field(&rate.r.to_bits().to_le_bytes());
    field(&(rate.n_max as u64).to_le_bytes());
    field(com_wg);
    field(com_wf);
    ByteHash.hash_iter_slices([bytes.as_slice()])
}

/// The two weight commitments of a TACO checkpoint and its digest.
pub struct Checkpoint<P: Pcs<F, EF>> {
    pub com_wg: Commitments<P>,
    pub com_wf: Commitments<P>,
    pub rate: Defaults,
    pub digest: [u8; 32],
}

/// `com_Wg` and `com_Wf` under one checkpoint digest at the rate `rate`.
pub fn commit_checkpoint<P: Pcs<F, EF>>(
    pcs: &P,
    params: &TacoParams,
    rate: &Defaults,
) -> Result<Checkpoint<P>> {
    let (tg, tf) = (part(&params.g, "g")?, part(&params.f, "f")?);
    if (&tg.checkpoint, &tg.checkpoint_sha256) != (&tf.checkpoint, &tf.checkpoint_sha256) {
        return Err(statement("the parts are of two checkpoints".into()));
    }
    if !(rate.r > 0.0 && rate.r <= 100.0) || rate.n_max == 0 {
        return Err(statement(format!(
            "the rate {} and N_max {}",
            rate.r, rate.n_max
        )));
    }
    let com_wg = commit_params(pcs, &params.g)?;
    // The compressor's head is never applied, and its commitment holds none.
    if let Some(head) = com_wg.layouts().keys().find(|n| n.starts_with("head.")) {
        return Err(statement(format!("com_Wg commits {head}")));
    }
    let com_wf = commit_params(pcs, &params.f)?;
    let digest = checkpoint_digest(tf, rate, &com_wg.digest(), &com_wf.digest());
    Ok(Checkpoint {
        com_wg,
        com_wf,
        rate: rate.clone(),
        digest,
    })
}

/// What a verifier of queries holds of a TACO checkpoint: its digest, the rate, and
/// the digests of the two parts, of which it uses `com_Wf`'s.
#[derive(Clone, Debug)]
pub struct TrustedCheckpoint {
    pub digest: [u8; 32],
    pub rate: Defaults,
    pub com_wg_digest: [u8; 32],
    pub com_wf_digest: [u8; 32],
}

impl TrustedCheckpoint {
    pub fn of<P: Pcs<F, EF>>(c: &Checkpoint<P>) -> Self {
        Self {
            digest: c.digest,
            rate: c.rate.clone(),
            com_wg_digest: c.com_wg.digest(),
            com_wf_digest: c.com_wf.digest(),
        }
    }

    /// `com_W` of a query is `com_Wf` of this checkpoint: the predictor's file is part
    /// `f` of the checkpoint, the checkpoint digest follows from the parts, and
    /// `com_W`'s digest is `com_Wf`'s. The verifier of the query then recomputes that
    /// digest from the file's metadata and `com_W`'s commitments, as for TabPFN v2.
    pub fn check_com_wf<C>(&self, f: &Params, com_w: &ComW<C>) -> Result<()> {
        let t = part(f, "f")?;
        if checkpoint_digest(t, &self.rate, &self.com_wg_digest, &self.com_wf_digest) != self.digest
        {
            return Err(statement(
                "the parts and the rate are not those of the trusted checkpoint".into(),
            ));
        }
        if com_w.digest() != self.com_wf_digest {
            return Err(statement(
                "com_W is not com_Wf of the trusted checkpoint".into(),
            ));
        }
        Ok(())
    }
}

// -------------------------------------------------------------------------------------
// the model inputs
// -------------------------------------------------------------------------------------

/// The statistics of a query: the schema of shard 0, whose grid the raw query rows
/// are on, and the statistics under `com_Sq`, those of shard 0 with the target 0.
#[derive(Clone, Debug)]
pub struct QueryStats {
    pub schema: Schema,
    pub stats: Stats,
}

/// Each row of `rows` is a raw row of the schema (`RawRows::check`).
fn check_rows(what: &str, values: &IntTensor, codes: &IntTensor, schema: &Schema) -> Result<()> {
    for i in 0..values.shape[0] {
        RawRows {
            values: values.select(0, i),
            codes: codes.select(0, i),
        }
        .check(schema)
        .map_err(|e| statement(format!("{what} row {i}: {e}")))?;
    }
    Ok(())
}

fn witness(message: String) -> TabpfnError {
    TabpfnError::Witness(message)
}

/// Every model input of a run from its raw rows (T1 review): for each shard, its
/// statistics refitted from its raw rows and labels (`Stats::fit`) against the
/// export's, its training features and targets under them, and for the queries,
/// their features under the statistics of shard 0 and their target 0. Returns the
/// statistics of `com_Sq`.
pub fn check_inputs(params: &TacoParams, run: &TacoRun) -> Result<QueryStats> {
    let classes = run.dims.n_classes;
    let (bits_g, frac_g) = prep::input_format(&params.g)?;
    let mut shard0 = None;
    for (j, shard) in run.shards.iter().enumerate() {
        let p = &shard.prep;
        let schema = Schema {
            exponents: shard.meta.exponents.clone(),
            classes,
            order: Vec::new(),
            relabel: Vec::new(),
        };
        schema.check(&params.f)?;
        check_rows(
            &format!("shard {j} training"),
            &p.train_values,
            &p.train_codes,
            &schema,
        )?;
        let raw = RawRows {
            values: p.train_values.clone(),
            codes: p.train_codes.clone(),
        };
        let stats = Stats::fit(&raw, &p.labels, &schema)?;
        let exported = Stats {
            impute: p.impute.clone(),
            mean: p.mean.clone(),
            squares: p.squares.clone(),
            divisor: p.divisor.clone(),
            test_target: p.test_target,
        };
        if stats != exported {
            return Err(witness(format!(
                "shard {j}: the statistics differ from those of its raw rows"
            )));
        }
        if prep::features(&stats, &raw, bits_g, frac_g)? != shard.train_features {
            return Err(witness(format!(
                "shard {j}: the model features differ from those of its raw rows"
            )));
        }
        let targets: Vec<i64> = p
            .labels
            .data
            .iter()
            .flat_map(|&y| [y << frac_g, 0])
            .collect();
        if shard.train_targets.data != targets {
            return Err(witness(format!(
                "shard {j}: the model targets differ from its labels"
            )));
        }
        // The K test rows are the last K training rows, with the target of M9
        // (`TacoRun::load`), of the statistics checked above.
        let target = [stats.test_target << frac_g, prep::NAN_CODE << frac_g];
        if shard.test_targets.data.chunks(2).any(|row| row != target) {
            return Err(witness(format!(
                "shard {j}: the test target is not {target:?}"
            )));
        }
        if j == 0 {
            shard0 = Some((schema, stats));
        }
    }
    let (schema, stats) = shard0.ok_or_else(|| statement("a run of no shard".into()))?;
    let stats = Stats {
        test_target: 0,
        ..stats
    };
    check_rows("query", &run.test_values, &run.test_codes, &schema)?;
    let (bits_f, frac_f) = prep::input_format(&params.f)?;
    let raw = RawRows {
        values: run.test_values.clone(),
        codes: run.test_codes.clone(),
    };
    if prep::features(&stats, &raw, bits_f, frac_f)? != run.test_features {
        return Err(witness(
            "the query features differ from those of the raw query rows under shard 0".into(),
        ));
    }
    let target = [0, prep::NAN_CODE << frac_f];
    if run.prep_meta.query_target != target
        || run.test_targets.data.chunks(2).any(|row| row != target)
    {
        return Err(witness(format!("a query target is not {target:?}")));
    }
    Ok(QueryStats { schema, stats })
}

/// The run of a TACO run's queries in the layout of a v2 `Run`: N is `K_tot`, the
/// cache is the predictor's, the test rows are the queries with their logits, and the
/// raw rows are those of shard 0 with the raw query rows as its test rows, under the
/// statistics of `com_Sq`. It has no training features, which the queries do not
/// read.
pub fn query_run(run: &TacoRun, q: &QueryStats) -> Result<Run> {
    let d = &run.dims;
    let shard = run
        .shards
        .first()
        .ok_or_else(|| statement("a run of no shard".into()))?;
    let s = &q.stats;
    Ok(Run {
        name: run.name.clone(),
        config_hash: run.config_hash.clone(),
        dims: Dims {
            N: d.K_tot,
            M: d.M,
            G: d.G,
            C: d.C,
            n_classes: d.n_classes,
            L: d.L,
        },
        train_features: IntTensor::new(vec![0, d.G, run.test_features.shape[2]], vec![]),
        train_targets: IntTensor::new(vec![0, 2], vec![]),
        test_features: run.test_features.clone(),
        test_targets: run.test_targets.clone(),
        column_embeddings: run.column_embeddings.clone(),
        logits: run.logits.clone(),
        proba: run.proba.clone(),
        y_test: run.y_test.clone(),
        cache_keys: run.cache_keys.clone(),
        cache_values: run.cache_values.clone(),
        trace_a: Vec::new(),
        trace_b: Vec::new(),
        trace_tensors: Default::default(),
        prep: Some(Prep {
            meta: shard.prep.meta.clone(),
            train_values: shard.prep.train_values.clone(),
            train_codes: shard.prep.train_codes.clone(),
            labels: shard.prep.labels.clone(),
            test_values: run.test_values.clone(),
            test_codes: run.test_codes.clone(),
            impute: s.impute.clone(),
            mean: s.mean.clone(),
            squares: s.squares.clone(),
            divisor: s.divisor.clone(),
            test_target: s.test_target,
        }),
    })
}

/// The sizes of the queries of a run of `query_run`: `K_tot` keys and G groups.
pub fn query_dims(run: &Run) -> QueryDims {
    QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    }
}

/// `com_Sq`: the statistics of the queries, under the label of `com_S` at the sizes
/// of the queries, i.e. N = `K_tot`, so that the query's verifier checks its digest
/// as it checks `com_S`'s.
pub fn commit_query_stats<P: Pcs<F, EF>>(
    pcs: &P,
    run: &Run,
    q: &QueryStats,
) -> Result<Commitments<P>> {
    prep::commit_stats(pcs, &q.schema, query_dims(run), &q.stats)
}

/// `com_Sq` as a verifier of raw queries trusts it. Only `derive` makes one: from the
/// statistics in the clear, which must be those of the `com_S_0` that the verifier of the
/// one-time phase accepted, with their target set to 0 and committed at the queries'
/// sizes. As such, the statistics a raw query is preprocessed under are those the
/// preprocessing proof bound to the raw training rows `com_R`.
#[derive(Clone, Debug)]
pub struct TrustedQueryStats<C>(prep::TrustedStats<C>);

impl<C: Clone + PartialEq> TrustedQueryStats<C> {
    /// `com_Sq` from `stats`, refused unless `stats` committed at the shard's sizes
    /// `shard` is `com_S_0`, commitment and digest. The commitments are
    /// deterministic, so that the verifier commits again rather than opens.
    pub fn derive<P: Pcs<F, EF, Commitment = C>>(
        pcs: &P,
        com_s0: &prep::TrustedStats<C>,
        shard: QueryDims,
        k_tot: usize,
        stats: &Stats,
    ) -> Result<Self> {
        let again = prep::commit_stats(pcs, &com_s0.schema, shard, stats)?;
        if again.digest != com_s0.digest || again.commitment() != &com_s0.com_s {
            return Err(statement(
                "the statistics of the queries are not those com_S_0 commits to".into(),
            ));
        }
        let query = Stats {
            test_target: 0,
            ..stats.clone()
        };
        let dims = QueryDims {
            n: k_tot,
            g: shard.g,
        };
        let com_sq = prep::commit_stats(pcs, &com_s0.schema, dims, &query)?;
        Ok(Self(prep::TrustedStats::of(&com_sq, com_s0.schema.clone())))
    }

    /// A `com_Sq` trusted as given, for the tests of the query's graph alone: it binds
    /// no statistics to the one-time phase.
    #[doc(hidden)]
    pub fn unchecked(stats: prep::TrustedStats<C>) -> Self {
        Self(stats)
    }

    pub fn stats(&self) -> &prep::TrustedStats<C> {
        &self.0
    }
}

/// The proof of queries of a run of `query_run` against `com_Wf` and the predictor's
/// cache, from their model inputs, or from their raw rows against `com_Sq`. The rows'
/// model inputs must be those their raw rows give under `com_Sq`'s statistics, which
/// the verifier derives from `com_S_0` (`TrustedQueryStats::derive`).
#[allow(clippy::too_many_arguments)]
pub fn prove_queries<P, T>(
    pcs: &P,
    f: &Params,
    com_wf: &Commitments<P>,
    com_kv: &Commitments<P>,
    com_sq: Option<&Commitments<P>>,
    run: &Run,
    rows: &[usize],
    settings: &Settings,
    t: &mut T,
) -> Result<(Vec<Query>, ProofOf<P>, ProveReport)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    part(f, "f")?;
    if com_sq.is_some() {
        prep::check_queries(f, run, &Stats::of_run(run)?)?;
    }
    super::prove_rows_from(pcs, f, com_wf, com_kv, com_sq, run, rows, settings, t)
}

/// Accept the proof of queries of a TACO checkpoint, the one entry point of their
/// verifier: `com_W` must be `com_Wf` of the trusted checkpoint
/// (`TrustedCheckpoint::check_com_wf`), and the proof is then that of TabPFN v2's
/// queries, from their model inputs, or from their raw rows against the `com_Sq` it
/// derived from `com_S_0`.
#[allow(clippy::too_many_arguments)]
pub fn verify_queries<P, T>(
    pcs: &P,
    f: &Params,
    checkpoint: &TrustedCheckpoint,
    trusted: &super::Trusted<P::Commitment>,
    stats: Option<&TrustedQueryStats<P::Commitment>>,
    queries: &[Query],
    settings: &Settings,
    proof: &ProofOf<P>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    checkpoint.check_com_wf(f, &trusted.com_w)?;
    match stats {
        Some(stats) => {
            super::verify_raw_rows(pcs, f, trusted, &stats.0, queries, settings, proof, t)
        }
        None => super::verify_rows(pcs, f, trusted, queries, settings, proof, t),
    }
}
