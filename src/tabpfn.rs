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
pub mod chunk;
pub mod chunk_advice;
pub mod offline;
pub mod query;
pub mod setup;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::gkr::{
    self, CommitPolicy, CostSheet, GkrError, Graph, Kind, ProofOf, ProofSize, Public, Witness,
};
use crate::logup::{Grouping, LogupError};
use crate::model::{IntTensor, ModelError, Params, Run};
use crate::pcs::Pcs;
use crate::poly::{EF, F, PolyError, Tensor};
use crate::sumcheck::Transcript;

pub use advice::row_witness;
pub use query::{QueryDims, QueryGraph};
pub use setup::{
    Commitments, cache_layout, cache_tensor, com_kv_digest, com_w_digest, com_w_layouts,
    commit_cache, commit_params,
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
}

pub type Result<T> = std::result::Result<T, TabpfnError>;

/// The public part of a query: the sizes, the public inputs of the row and the logits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub dims: QueryDims,
    /// `(G, 2 · features_per_group)` on the input grid.
    pub features: IntTensor,
    /// `(n_target,)`.
    pub targets: IntTensor,
    /// `(n_out,)`.
    pub logits: IntTensor,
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
    let mut onehot = vec![0i64; c];
    onehot[c - 1] = 1;
    let mut select = vec![0i64; c * a.max_groups];
    for k in 0..g {
        select[k * a.max_groups + k] = 1;
    }
    let mut out = BTreeMap::new();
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
    out.insert(
        "in.target_row".to_string(),
        Tensor::<F>::from_int(&["column"], &IntTensor::new(vec![c], onehot))?,
    );
    out.insert(
        "in.columns".to_string(),
        Tensor::<F>::from_int(
            &["column", "group"],
            &IntTensor::new(vec![c, a.max_groups], select),
        )?,
    );
    Ok(out)
}

/// The logits as the graph's output tensor `(column, logit)` of one column.
pub fn logits_tensor(query: &Query) -> Result<Tensor<F>> {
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

/// The graph of a query under the settings.
pub fn graph(params: &Params, dims: QueryDims, settings: &Settings) -> Result<Graph> {
    QueryGraph::build(
        params,
        dims,
        settings.policy.clone(),
        settings.limb_bits,
        settings.grouping,
    )
}

/// The verifier's view of a query: the commitments it holds and the outputs.
pub fn public<P: Pcs<F, EF>>(
    graph: &Graph,
    pcs: &P,
    params: &Params,
    com_w: &BTreeMap<String, P::Commitment>,
    com_kv: &P::Commitment,
    query: &Query,
) -> Result<Public<P::Commitment>> {
    let inputs = public_inputs(params, query)?;
    let mut commitments = BTreeMap::new();
    for n in &graph.nodes {
        let c = match &n.kind {
            Kind::Param => com_w
                .get(&n.name)
                .cloned()
                .ok_or_else(|| TabpfnError::Statement(format!("{} is not in com_W", n.name)))?,
            Kind::Input if n.name == "cache" => com_kv.clone(),
            Kind::Input => {
                let t = inputs
                    .get(&n.name)
                    .ok_or_else(|| TabpfnError::Statement(format!("no public input {}", n.name)))?;
                pcs.commit(&Tensor::new(n.layout.clone(), t.evals().to_vec())?)
                    .0
            }
            _ => continue,
        };
        commitments.insert(n.name.clone(), c);
    }
    let outputs = graph
        .outputs
        .iter()
        .map(|&o| Ok((graph.nodes[o].name.clone(), logits_tensor(query)?)))
        .collect::<Result<_>>()?;
    Ok(Public {
        commitments,
        outputs,
    })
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
    let start = Instant::now();
    let query = Query::of_run(params, run, row)?;
    let graph = graph(params, query.dims, settings)?;
    let graph_time = start.elapsed();
    let start = Instant::now();
    let (given, logits) = row_witness(&graph, params, run, row, &settings.policy)?;
    if logits.data != query.logits.data {
        return Err(TabpfnError::Witness(
            "the logits differ from the export".into(),
        ));
    }
    let advice = start.elapsed();
    let start = Instant::now();
    let mut sheet = CostSheet::default();
    let witness: Witness = gkr::complete(&graph, &given, &mut sheet)?;
    let complete = start.elapsed();
    let start = Instant::now();
    let (proof, prover_sheet) = prove_witness(pcs, com_w, com_kv, &graph, &witness, t)?;
    let prove = start.elapsed();
    let committed_entries = graph
        .nodes
        .iter()
        .filter(|n| n.kind.is_advice())
        .map(|n| n.layout.len())
        .sum();
    sheet.merge(&prover_sheet);
    Ok((
        query,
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

/// What a verifier holds of the setup: the commitments of `com_W` and `com_KV` and
/// the digests it trusts, that of the checkpoint and that of the training set.
#[derive(Clone, Debug)]
pub struct Trusted<C> {
    pub com_w: BTreeMap<String, C>,
    pub com_w_digest: [u8; 32],
    pub com_kv: C,
    pub com_kv_digest: [u8; 32],
}

impl<C: Clone> Trusted<C> {
    /// The verifier's view of commitments made by the setup.
    pub fn of<P: Pcs<F, EF, Commitment = C>>(
        com_w: &Commitments<P>,
        com_kv: &Commitments<P>,
    ) -> Result<Self> {
        let (c, _) = com_kv
            .known
            .get("cache")
            .ok_or_else(|| TabpfnError::Statement("com_KV commits no cache".into()))?;
        Ok(Self {
            com_w: com_w.commitments(),
            com_w_digest: com_w.digest,
            com_kv: c.clone(),
            com_kv_digest: com_kv.digest,
        })
    }
}

/// Both digests bind the statement before any challenge: the shifts and widths of
/// the parameter file, which the graph is built from, and the sizes of the cache.
fn observe_digests<T: Transcript<F, EF>>(com_w: &[u8; 32], com_kv: &[u8; 32], t: &mut T) {
    t.observe_label(com_w);
    t.observe_label(com_kv);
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
    observe_digests(&com_w.digest, &com_kv.digest, t);
    Ok(gkr::prove_with(
        graph,
        pcs,
        witness,
        &[&com_w.known, &com_kv.known],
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
    if com_w_digest(params, &trusted.com_w)? != trusted.com_w_digest {
        return Err(TabpfnError::Statement(
            "the parameter file and com_W are not those of the trusted checkpoint".into(),
        ));
    }
    let (n, c) = (query.dims.n, query.dims.columns());
    if com_kv_digest(params, n, c, &trusted.com_kv)? != trusted.com_kv_digest {
        return Err(TabpfnError::Statement(
            "com_KV and the sizes of the query are not those of the trusted training set".into(),
        ));
    }
    let graph = graph(params, query.dims, settings)?;
    let public = public(&graph, pcs, params, &trusted.com_w, &trusted.com_kv, query)?;
    observe_digests(&trusted.com_w_digest, &trusted.com_kv_digest, t);
    gkr::verify(&graph, pcs, &public, proof, t)?;
    Ok(())
}

/// The bytes of a proof under a commitment scheme.
pub fn proof_size<P: Pcs<F, EF>>(pcs: &P, proof: &ProofOf<P>) -> ProofSize {
    proof.size(pcs)
}
