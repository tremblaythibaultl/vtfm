//! The model mapped to the graph prover (plan, Sections 2 and 6, item 7): the
//! commitments of the setup, the graph of a query, its advice from the model, and
//! the statement, the proof and the verification of the online phase.
//!
//! The statement of a query is `logits = PhaseB(W, KV, x)` for the parameters under
//! `com_W`, the cache under `com_KV`, the public model inputs `x` of one test row and
//! its public logits (plan, Section 2). `setup` makes the two commitments, `query`
//! builds the graph, which depends on the sizes of the training set and of the row
//! and on the public metadata of the parameters only, and `advice` derives the
//! witness of a row from `model`. The verifier builds the same graph, binds `com_W`,
//! `com_KV` and its own commitments to the public inputs, and evaluates the claim on
//! the logits from the public logits.

pub mod advice;
mod arith;
pub mod bounds;
pub mod chunk;
pub mod chunk_advice;
pub mod ensemble;
pub mod offline;
pub mod prep;
pub mod query;
pub mod setup;
pub mod taco;
pub mod taco_offline;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::gkr::{self, CommitPolicy, CostSheet, GkrError, Graph, Kind, ProofOf, Public, Witness};
use crate::logup::{Grouping, LogupError};
use crate::model::{IntTensor, ModelError, Params, Run};
use crate::pcs::Pcs;
use crate::poly::{EF, F, PolyError, Tensor};
use crate::sumcheck::Transcript;

pub use advice::row_witness;
pub use query::{QueryDims, QueryGraph};
pub use setup::{
    ComW, Commitments, ViewsProof, cache_layout, cache_tensor, com_kv_digest, com_w_digest,
    com_w_layouts, commit_cache, commit_params, prove_views,
};

#[derive(Debug, Error)]
pub enum TabpfnError {
    #[error(transparent)]
    Gkr(#[from] GkrError),
    #[error(transparent)]
    Logup(#[from] LogupError),
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The statement is not one the graph proves.
    #[error("statement: {0}")]
    Statement(String),
    /// The model's pass disagrees with the advice computed beside it, or a width of
    /// the arithmetisation does not hold the honest values.
    #[error("witness: {0}")]
    Witness(String),
    /// A statement written by `Offline::save` is not read back, or is another's.
    #[error("prepared statement: {0}")]
    Prepared(String),
}

pub type Result<T> = std::result::Result<T, TabpfnError>;

/// The public part of a query: the sizes, the public inputs of the row and the logits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub dims: QueryDims,
    /// `(G, 2 · features_per_group)` on the input grid; empty for a raw row.
    pub features: IntTensor,
    /// `(n_target,)`; empty for a raw row.
    pub targets: IntTensor,
    /// `(n_out,)`.
    pub logits: IntTensor,
    /// The raw row, `(G, 2)` values and codes, from which the proof derives the model
    /// inputs (M9), in place of the model inputs.
    pub raw: Option<prep::RawRows>,
}

impl Query {
    /// Test row `row` of a run, with its exported logits.
    pub fn of_run(params: &Params, run: &Run, row: usize) -> Result<Self> {
        let n_out = params.arch.n_out;
        if row >= run.dims.M {
            return Err(TabpfnError::Statement(format!(
                "row {row} of {} test rows",
                run.dims.M
            )));
        }
        let features = run.test_features.select(0, row);
        let targets = run.test_targets.select(0, row);
        let logits = IntTensor::new(
            vec![n_out],
            run.logits.data[row * n_out..(row + 1) * n_out].to_vec(),
        );
        Ok(Self {
            dims: QueryDims {
                n: run.dims.N,
                g: run.dims.G,
            },
            features,
            targets,
            logits,
            raw: None,
        })
    }

    /// Test row `row` of a run exported with its raw rows, as its raw row and logits.
    pub fn raw_of_run(params: &Params, run: &Run, row: usize) -> Result<Self> {
        let model = Self::of_run(params, run, row)?;
        Ok(Self {
            features: IntTensor::new(vec![0], vec![]),
            targets: IntTensor::new(vec![0], vec![]),
            raw: Some(prep::RawRows::test_row(run, row)?),
            ..model
        })
    }
}

/// The public input tensors of a row, which the prover and the verifier both build:
/// the features on the `G` feature columns and the targets on the target column,
/// zero elsewhere, the one-hot of the target column, and the selection of the first
/// `G` rows of the column embeddings.
pub fn public_inputs(params: &Params, query: &Query) -> Result<BTreeMap<String, Tensor<F>>> {
    let a = &params.arch;
    let (g, c) = (query.dims.g, query.dims.columns());
    if let Some(raw) = &query.raw {
        let mut out = prep::query_public(params, query.dims, raw)?;
        out.extend(selections(params, c, g)?);
        return Ok(out);
    }
    let fpg = 2 * a.features_per_group;
    if query.features.shape != [g, fpg] || query.targets.ndim() != 1 {
        return Err(TabpfnError::Statement(format!(
            "inputs {:?} and {:?} for {g} groups",
            query.features.shape, query.targets.shape
        )));
    }
    let n_target = params
        .layers
        .get("embed.target")
        .ok_or_else(|| TabpfnError::Statement("no layer embed.target".into()))?
        .weight
        .shape[1];
    if query.targets.len() != n_target {
        return Err(TabpfnError::Statement(format!(
            "{} targets for a target embedding of {n_target}",
            query.targets.len()
        )));
    }
    // The model clamps its inputs, the graph does not: an input outside its clamp
    // would be another function, and one of 40 bits would wrap past p. The inputs
    // are public, so the check is the verifier's own.
    for (key, t) in [
        ("input.features:input", &query.features),
        ("input.targets:input", &query.targets),
    ] {
        let bits = *params
            .clamp_bits
            .get(key)
            .ok_or_else(|| TabpfnError::Statement(format!("no clamp width for {key}")))?;
        let bound = 1i64 << (bits - 1);
        if let Some(v) = t.data.iter().find(|&&v| !(-bound..bound).contains(&v)) {
            return Err(TabpfnError::Statement(format!(
                "the public input {v} is outside the {bits} bits of {key}"
            )));
        }
    }
    let mut feat = vec![0i64; c * fpg];
    feat[..g * fpg].copy_from_slice(&query.features.data);
    let mut tgt = vec![0i64; c * n_target];
    tgt[(c - 1) * n_target..].copy_from_slice(&query.targets.data);
    let mut out = selections(params, c, g)?;
    out.insert(
        "in.features".to_string(),
        Tensor::<F>::from_int(&["column", "feature"], &IntTensor::new(vec![c, fpg], feat))?,
    );
    out.insert(
        "in.targets".to_string(),
        Tensor::<F>::from_int(
            &["column", "target"],
            &IntTensor::new(vec![c, n_target], tgt),
        )?,
    );
    Ok(out)
}

/// The one-hot of the target column and the selection of the first `G` rows of the
/// column embeddings.
fn selections(params: &Params, c: usize, g: usize) -> Result<BTreeMap<String, Tensor<F>>> {
    let a = &params.arch;
    let mut onehot = vec![0i64; c];
    onehot[c - 1] = 1;
    let mut select = vec![0i64; c * a.max_groups];
    for k in 0..g {
        select[k * a.max_groups + k] = 1;
    }
    Ok([
        (
            "in.target_row".to_string(),
            Tensor::<F>::from_int(&["column"], &IntTensor::new(vec![c], onehot))?,
        ),
        (
            "in.columns".to_string(),
            Tensor::<F>::from_int(
                &["column", "group"],
                &IntTensor::new(vec![c, a.max_groups], select),
            )?,
        ),
    ]
    .into())
}

/// The logits as the graph's output tensor `(column, logit)` of one column.
fn logits_tensor(query: &Query) -> Result<Tensor<F>> {
    let n = query.logits.len();
    Ok(Tensor::<F>::from_int(
        &["column", "logit"],
        &query.logits.clone().reshape(vec![1, n]),
    )?)
}

/// The settings of the arithmetisation which the plan leaves to measurement.
#[derive(Clone, Debug)]
pub struct Settings {
    pub policy: CommitPolicy,
    pub limb_bits: u32,
    pub grouping: Grouping,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            policy: CommitPolicy::default(),
            limb_bits: crate::logup::DEFAULT_LIMB_BITS,
            grouping: Grouping::PerTable,
        }
    }
}

impl Settings {
    /// The limbs of a query by default, `prove-online`: a query has few lookups
    /// beside the rows of its range tables, and limbs of 18 bits prove it faster
    /// than limbs of 20 at every N measured, up to 2048 (`speed.md`, Section 7).
    pub const QUERY_LIMB_BITS: u32 = 18;
    /// The limbs of the one-time phase by default, `prove-offline`.
    pub const ONE_TIME_LIMB_BITS: u32 = 22;
    /// The most bits of the indices of a wide table of the exponential in the
    /// one-time phase by default.
    pub const ONE_TIME_WIDE_BITS: u32 = 26;

    /// The settings of a query by default.
    pub fn query() -> Self {
        Self {
            limb_bits: Self::QUERY_LIMB_BITS,
            ..Self::default()
        }
    }

    /// The settings of the one-time phase by default: limbs of 22 bits, the quotients
    /// reduced through, and the exponential of the softmax in a wide table at the
    /// sites whose pairs fill it (`speed.md`, Sections 6 and 7).
    pub fn one_time() -> Self {
        Self {
            policy: CommitPolicy::reduced_quotients()
                .with_wide_exp(Self::ONE_TIME_WIDE_BITS, crate::gkr::WideExp::FILL),
            limb_bits: Self::ONE_TIME_LIMB_BITS,
            grouping: Grouping::PerTable,
        }
    }
}

/// The graph of a query under the settings.
pub fn graph(params: &Params, dims: QueryDims, settings: &Settings) -> Result<Graph> {
    graph_from(params, dims, false, settings)
}

/// The graph of a query from its raw row (M9), or from its model inputs.
pub fn graph_from(
    params: &Params,
    dims: QueryDims,
    raw: bool,
    settings: &Settings,
) -> Result<Graph> {
    QueryGraph::build_from(
        params,
        dims,
        raw,
        settings.policy.clone(),
        settings.limb_bits,
        settings.grouping,
    )
}

/// The inputs of a query graph committed outside it: the cache, and the statistics of
/// a raw row.
const COMMITTED_INPUTS: [&str; 2] = ["cache", "stats"];

/// The verifier's view of a query: `com_W` and `com_KV` with their members, the
/// public inputs, which it holds and evaluates itself, and the logits.
pub fn public<C: Clone>(
    graph: &Graph,
    params: &Params,
    trusted: &Trusted<C>,
    stats: Option<&prep::TrustedStats<C>>,
    query: &Query,
) -> Result<Public<C>> {
    let (n, c) = (query.dims.n, query.dims.columns());
    let inputs = public_inputs(params, query)?;
    let mut values = BTreeMap::new();
    for node in &graph.nodes {
        if matches!(node.kind, Kind::Input) && !COMMITTED_INPUTS.contains(&node.name.as_str()) {
            let t = inputs
                .get(&node.name)
                .ok_or_else(|| TabpfnError::Statement(format!("no public input {}", node.name)))?;
            values.insert(
                node.name.clone(),
                Tensor::new(node.layout.clone(), t.evals().to_vec())?,
            );
        }
    }
    let outputs = graph
        .outputs
        .iter()
        .map(|&o| Ok((graph.nodes[o].name.clone(), logits_tensor(query)?)))
        .collect::<Result<_>>()?;
    let mut groups = setup::com_w_whole(&setup::com_w_committed(
        params,
        trusted.com_w.commitments(),
    )?)
    .to_vec();
    groups.push(setup::com_kv_committed(params, n, c, &trusted.com_kv)?);
    match (&query.raw, stats) {
        (Some(_), Some(stats)) => groups.push(prep::com_s_committed(query.dims, &stats.com_s)?),
        (None, None) => {}
        _ => {
            return Err(TabpfnError::Statement(
                "a raw row is proven against com_S, a row of model inputs without it".into(),
            ));
        }
    }
    Ok(Public {
        groups,
        values,
        outputs,
    })
}

/// Whether a graph reads a tensor of a commitment.
pub fn reads<C>(graph: &Graph, group: &gkr::Committed<C>) -> bool {
    group.names().any(|n| graph.id(n).is_some())
}

/// The names of the public inputs of a query graph, which the verifier holds.
fn public_names(graph: &Graph) -> Vec<&str> {
    graph
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, Kind::Input) && !COMMITTED_INPUTS.contains(&n.name.as_str()))
        .map(|n| n.name.as_str())
        .collect()
}

/// What proving a query took, apart from the proof.
#[derive(Clone, Debug)]
pub struct ProveReport {
    pub graph: Duration,
    /// The model's pass and the advice beside it.
    pub advice: Duration,
    /// The limbs and the multiplicities.
    pub complete: Duration,
    pub prove: Duration,
    pub sheet: CostSheet,
    pub committed_entries: usize,
}

/// The proof of test row `row` of a run against `com_W` and `com_KV`.
#[allow(clippy::too_many_arguments)]
pub fn prove<P, T>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    run: &Run,
    row: usize,
    settings: &Settings,
    t: &mut T,
) -> Result<(Query, ProofOf<P>, ProveReport)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    let (mut queries, proof, report) =
        prove_rows(pcs, params, com_w, com_kv, run, &[row], settings, t)?;
    Ok((queries.remove(0), proof, report))
}

/// The proof of several test rows of a run in one proof (M8), which opens `com_W`
/// and `com_KV` once for all of them.
#[allow(clippy::too_many_arguments)]
pub fn prove_rows<P, T>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    run: &Run,
    rows: &[usize],
    settings: &Settings,
    t: &mut T,
) -> Result<(Vec<Query>, ProofOf<P>, ProveReport)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_rows_from(pcs, params, com_w, com_kv, None, run, rows, settings, t)
}

/// The proof of several test rows of a run from their raw rows (M9), against the
/// statistics under `com_S` besides `com_W` and `com_KV`.
#[allow(clippy::too_many_arguments)]
pub fn prove_raw_rows<P, T>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    com_s: &Commitments<P>,
    run: &Run,
    rows: &[usize],
    settings: &Settings,
    t: &mut T,
) -> Result<(Vec<Query>, ProofOf<P>, ProveReport)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prep::check_run(params, run)?;
    prove_rows_from(
        pcs,
        params,
        com_w,
        com_kv,
        Some(com_s),
        run,
        rows,
        settings,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_rows_from<P, T>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    com_s: Option<&Commitments<P>>,
    run: &Run,
    rows: &[usize],
    settings: &Settings,
    t: &mut T,
) -> Result<(Vec<Query>, ProofOf<P>, ProveReport)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    let start = Instant::now();
    let raw = com_s.is_some();
    let queries: Vec<Query> = rows
        .iter()
        .map(|&row| {
            if raw {
                Query::raw_of_run(params, run, row)
            } else {
                Query::of_run(params, run, row)
            }
        })
        .collect::<Result<_>>()?;
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let graph = graph_from(params, dims, raw, settings)?;
    let graph_time = start.elapsed();
    let (mut advice, mut complete) = (Duration::ZERO, Duration::ZERO);
    let mut sheet = CostSheet::default();
    let mut witnesses = Vec::with_capacity(rows.len());
    for &row in rows {
        let start = Instant::now();
        let (given, _) = row_witness(&graph, params, run, row, &settings.policy)?;
        advice += start.elapsed();
        let start = Instant::now();
        witnesses.push(gkr::complete(&graph, &given, &mut sheet)?);
        complete += start.elapsed();
    }
    let start = Instant::now();
    let refs: Vec<&Witness> = witnesses.iter().collect();
    let (proof, prover_sheet) = prove_with_stats(pcs, com_w, com_kv, com_s, &graph, &refs, t)?;
    let prove = start.elapsed();
    let committed_entries = rows.len()
        * graph
            .nodes
            .iter()
            .filter(|n| n.kind.is_advice())
            .map(|n| n.layout.len())
            .sum::<usize>();
    sheet.merge(&prover_sheet);
    Ok((
        queries,
        proof,
        ProveReport {
            graph: graph_time,
            advice,
            complete,
            prove,
            sheet,
            committed_entries,
        },
    ))
}

/// What a verifier holds of the setup: `com_W` as it trusts it, i.e. committed by
/// itself or with its views proof verified (`ComW`), and `com_KV` with the digest
/// of the training set.
#[derive(Clone, Debug)]
pub struct Trusted<C> {
    pub com_w: ComW<C>,
    pub com_kv: C,
    pub com_kv_digest: [u8; 32],
}

impl<C: Clone + serde::Serialize> Trusted<C> {
    /// The verifier's view of commitments made by the setup.
    pub fn of<P: Pcs<F, EF, Commitment = C>>(
        com_w: &Commitments<P>,
        com_kv: &Commitments<P>,
    ) -> Result<Self> {
        if com_kv.layouts().keys().ne(["cache"]) || com_kv.groups.len() != 1 {
            return Err(TabpfnError::Statement(
                "com_KV is one commitment, to the cache".into(),
            ));
        }
        Ok(Self {
            com_w: ComW::of(com_w),
            com_kv: com_kv.commitment().clone(),
            com_kv_digest: com_kv.digest,
        })
    }
}

/// Both digests bind the statement before any challenge: the shifts and widths of
/// the parameter file, which the graph is built from, and the sizes of the cache;
/// and the digest of `com_S`, which binds the schema, for a raw row.
fn observe_digests<T: Transcript<F, EF>>(
    com_w: &[u8; 32],
    com_kv: &[u8; 32],
    com_s: Option<&[u8; 32]>,
    t: &mut T,
) {
    t.observe_label(com_w);
    t.observe_label(com_kv);
    if let Some(d) = com_s {
        t.observe_label(d);
    }
}

/// The proof of a complete witness of a query graph against `com_W` and `com_KV`.
pub fn prove_witness<P, T>(
    pcs: &P,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    graph: &Graph,
    witness: &Witness,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_with_stats(pcs, com_w, com_kv, None, graph, &[witness], t)
}

/// The proof of complete witnesses of one query graph of raw rows in one proof.
pub fn prove_raw_witnesses<P, T>(
    pcs: &P,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    com_s: &Commitments<P>,
    graph: &Graph,
    witnesses: &[&Witness],
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_with_stats(pcs, com_w, com_kv, Some(com_s), graph, witnesses, t)
}

fn prove_with_stats<P, T>(
    pcs: &P,
    com_w: &Commitments<P>,
    com_kv: &Commitments<P>,
    com_s: Option<&Commitments<P>>,
    graph: &Graph,
    witnesses: &[&Witness],
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    observe_digests(&com_w.digest, &com_kv.digest, com_s.map(|c| &c.digest), t);
    let known: Vec<&gkr::Known<P>> = setup::com_w_whole(&com_w.groups)
        .iter()
        .chain(com_kv.known())
        .chain(com_s.into_iter().flat_map(|c| c.known()))
        .collect();
    Ok(gkr::prove_batch(
        graph,
        pcs,
        witnesses,
        &known,
        &public_names(graph),
        t,
    )?)
}

/// Accept the proof of a query against the trusted `com_W` and `com_KV`: their
/// digests are recomputed from the metadata of the parameter file, the sizes of the
/// query and the commitments, and must be the trusted ones.
pub fn verify<P, T>(
    pcs: &P,
    params: &Params,
    trusted: &Trusted<P::Commitment>,
    query: &Query,
    settings: &Settings,
    proof: &ProofOf<P>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    verify_rows(
        pcs,
        params,
        trusted,
        std::slice::from_ref(query),
        settings,
        proof,
        t,
    )
}

/// Accept the proof of several queries of one training set, in their order.
pub fn verify_rows<P, T>(
    pcs: &P,
    params: &Params,
    trusted: &Trusted<P::Commitment>,
    queries: &[Query],
    settings: &Settings,
    proof: &ProofOf<P>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    verify_rows_from(pcs, params, trusted, None, queries, settings, proof, t)
}

/// Accept the proof of several queries of raw rows (M9) against the trusted `com_W`,
/// `com_KV` and `com_S`, whose digest binds the schema the rows are checked against.
#[allow(clippy::too_many_arguments)]
pub fn verify_raw_rows<P, T>(
    pcs: &P,
    params: &Params,
    trusted: &Trusted<P::Commitment>,
    stats: &prep::TrustedStats<P::Commitment>,
    queries: &[Query],
    settings: &Settings,
    proof: &ProofOf<P>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    verify_rows_from(
        pcs,
        params,
        trusted,
        Some(stats),
        queries,
        settings,
        proof,
        t,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_rows_from<P, T>(
    pcs: &P,
    params: &Params,
    trusted: &Trusted<P::Commitment>,
    stats: Option<&prep::TrustedStats<P::Commitment>>,
    queries: &[Query],
    settings: &Settings,
    proof: &ProofOf<P>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    let Some(first) = queries.first() else {
        return Err(TabpfnError::Statement("a proof of no query".into()));
    };
    if queries.iter().any(|q| q.dims != first.dims) {
        return Err(TabpfnError::Statement(
            "the queries of a proof are of one training set".into(),
        ));
    }
    if let Some(stats) = stats {
        if prep::com_s_digest(&stats.schema, first.dims, &stats.com_s)? != stats.digest {
            return Err(TabpfnError::Statement(
                "com_S, the sizes and the schema are not those of the trusted training set".into(),
            ));
        }
        for q in queries {
            q.raw
                .as_ref()
                .ok_or_else(|| TabpfnError::Statement("a query of no raw row".into()))?
                .check(&stats.schema)?;
        }
    }
    if com_w_digest(&pcs.describe(), params, trusted.com_w.commitments())? != trusted.com_w.digest()
    {
        return Err(TabpfnError::Statement(
            "the parameter file and com_W are not those of the trusted checkpoint".into(),
        ));
    }
    let (n, c) = (first.dims.n, first.dims.columns());
    if com_kv_digest(params, n, c, &trusted.com_kv)? != trusted.com_kv_digest {
        return Err(TabpfnError::Statement(
            "com_KV and the sizes of the query are not those of the trusted training set".into(),
        ));
    }
    let graph = graph_from(params, first.dims, stats.is_some(), settings)?;
    let publics: Vec<Public<P::Commitment>> = queries
        .iter()
        .map(|q| public(&graph, params, trusted, stats, q))
        .collect::<Result<_>>()?;
    let statements: Vec<_> = publics.iter().map(|p| (&p.values, &p.outputs)).collect();
    observe_digests(
        &trusted.com_w.digest(),
        &trusted.com_kv_digest,
        stats.map(|s| &s.digest),
        t,
    );
    gkr::verify_batch(&graph, pcs, &publics[0].groups, &statements, proof, t)?;
    Ok(())
}
