//! The one-time phase of TACO on one shard (T3, `docs/taco.md`, Section 2, and
//! `docs/t3.md`): the chaining `com_R → com_X_0, com_S_0 → com_KVg_0 → com_Z_0 →
//! com_KV`, its statement digest, its prover and its verifier.
//!
//! The verifier holds the TACO checkpoint, `com_Wg` and `com_Wf` under the checkpoint
//! digest which binds r and `N_max`, and `com_R` with the digest it trusts, which
//! binds N, G and the schema. It derives the shard and K from N, r and `N_max`. The
//! prover proves, in this order:
//!
//! 1. the preprocessing of M9 on the shard (Decision 7), unchanged, which outputs
//!    `com_X_0` and `com_S_0`;
//! 2. phase A of the compressor from `com_X_0`, under a cut, its last block on every
//!    column (Decision 8), whose cache is `com_KVg_0`;
//! 3. the compressor's K test rows (Decision 4), the shard's last K rows of
//!    `com_X_0` with the target of `com_S_0`, against `com_KVg_0`, whose output is
//!    `com_Z_0`;
//! 4. phase A of the predictor from the MLP of `com_Wg` on `com_Z_0` (Decision 9),
//!    under a cut, whose cache is `com_KV`.
//!
//! Every commitment of the prover is made before any proof, and the statement digest
//! binds the checkpoint, `com_R`, the sizes, every digest above, the two cuts and the
//! boundaries of each. Each chunk is proven in a transcript of its own which first
//! observes the statement digest and the chunk's label, the network's included, so
//! that no chunk moves to another place, network or statement. The preprocessing
//! proof keeps the transcript of M9, and the statement binds its outputs. On
//! acceptance the verifier returns the digest of `com_KV`, which a verifier of
//! queries trusts, and `com_S_0`, from which `OneTimeAccepted::query_stats` derives
//! `com_Sq`.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use p3_symmetric::CryptographicHasher;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::chunk::{Chunk, ChunkGraph, Cut, Net, Z, boundary_layouts, plan};
use super::chunk_advice::{
    Source, column_selection, net_pass, net_witness, rows_witness, test_target_tensor, z_tensor,
};
use super::offline::{
    ChunkReport, boundary_groups, com_x_committed, hex, io, pairs, read_groups, read_tensor,
    write_tensor,
};
use super::prep::{self, PrepCommitments, PrepProof, PrepReport, Stats, TrustedRaw, TrustedStats};
use super::query::QueryDims;
use super::setup::{
    ComW, Commitments, cache_layout, cache_tensor, com_kv_committed, com_kv_digest,
    com_w_committed, com_w_digest, com_w_parts, digest_of, members,
};
use super::taco::TrustedCheckpoint;
use super::{Result, Settings, TabpfnError, reads};
use crate::gkr::{self, Committed, CostSheet, Graph, Kind, Known, Proof, ProofOf, Public, Witness};
use crate::hash::ByteHash;
use crate::model::taco_export::{Shard, keep_count};
use crate::model::{Cache, IntTensor, Params, Run, TacoParams, TacoRun};
use crate::pcs::Pcs;
use crate::poly::{EF, F, Layout, Tensor, Values};
use crate::sumcheck::{ProofTranscript, Transcript};

fn statement(message: impl Into<String>) -> TabpfnError {
    TabpfnError::Statement(message.into())
}

/// The largest context which the predictor proves in one chunk (Decision 9 of
/// `taco.md`); a larger one is cut by blocks.
pub const ONE_CHUNK_CONTEXT: usize = 256;

/// The predictor's cut of Decision 9: one chunk for `K_tot ≤ 256`, by blocks above.
pub fn predictor_cut(k_tot: usize) -> Cut {
    if k_tot <= ONE_CHUNK_CONTEXT {
        Cut::None
    } else {
        Cut::Block
    }
}

/// The cuts of the two phases A.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cuts {
    pub g: Cut,
    pub f: Cut,
}

/// The sizes of the one-time phase on one shard, which the verifier derives from N,
/// G, r and `N_max`: the shard is the whole training set, of which the compressor
/// keeps the last K rows, and `K_tot = K`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// The shard's rows and groups.
    pub shard: QueryDims,
    /// The rows it keeps.
    pub k: usize,
}

impl Sizes {
    /// The sizes of a training set of `dims` at the rate `r` in percent and `N_max`:
    /// one shard when `N ≤ N_max`, K = `max(1, ⌈N r / 100⌉)`. Several shards are T4's.
    pub fn of(dims: QueryDims, r: f64, n_max: usize) -> Result<Self> {
        if dims.n == 0 || n_max == 0 || !(r > 0.0 && r <= 100.0) {
            return Err(statement(format!(
                "N = {}, r = {r} and N_max = {n_max}",
                dims.n
            )));
        }
        if dims.n > n_max {
            return Err(statement(format!(
                "N = {} > N_max = {n_max}: {} shards, and T3 proves one",
                dims.n,
                dims.n.div_ceil(n_max)
            )));
        }
        Ok(Self {
            shard: dims,
            k: keep_count(dims.n, r),
        })
    }

    /// The predictor's context rows, `K_tot`.
    pub fn context(&self) -> QueryDims {
        QueryDims {
            n: self.k,
            g: self.shard.g,
        }
    }

    /// The layout of `com_Z`: `(row, column, lane)`, K rows.
    pub fn z_layout(&self, params: &Params) -> Result<Layout> {
        Ok(Layout::new(&[
            ("row", self.k),
            ("column", self.shard.columns()),
            ("lane", params.arch.E),
        ])?)
    }
}

/// A chunk of the one-time phase: a chunk of one network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TacoChunk {
    pub net: Net,
    pub chunk: Chunk,
}

impl TacoChunk {
    /// The label which binds the chunk in its transcript: the network, the
    /// compressor's with its shard, then the chunk.
    pub fn label(&self) -> String {
        match self.net {
            Net::Compressor => format!("g0 {}", self.chunk.label()),
            n => format!("{} {}", n.name(), self.chunk.label()),
        }
    }
}

/// The chunks of the one-time phase on one shard, in order: phase A of the compressor
/// under its cut, its test rows, phase A of the predictor under its cut.
pub fn chunks(params: &TacoParams, sizes: Sizes, cuts: Cuts) -> Vec<TacoChunk> {
    let g = plan(&params.g, sizes.shard, cuts.g)
        .into_iter()
        .map(|chunk| TacoChunk {
            net: Net::Compressor,
            chunk,
        });
    let rows = std::iter::once(TacoChunk {
        net: Net::Compressor,
        chunk: Chunk::Rows(sizes.k),
    });
    let f = plan(&params.f, sizes.context(), cuts.f)
        .into_iter()
        .map(|chunk| TacoChunk {
            net: Net::Predictor,
            chunk,
        });
    g.chain(rows).chain(f).collect()
}

/// The graph of a chunk under the settings; the boundaries it reads have the layouts
/// of its network's cut.
pub fn chunk_graph(
    params: &TacoParams,
    sizes: Sizes,
    cuts: Cuts,
    c: TacoChunk,
    settings: &Settings,
) -> Result<Graph> {
    let (p, mlp, dims, cut) = match c.net {
        Net::Compressor => (&params.g, None, sizes.shard, cuts.g),
        Net::Predictor => (&params.f, Some(&params.g), sizes.context(), cuts.f),
        Net::V2 => return Err(statement("TabPFN v2 in TACO's one-time phase")),
    };
    let graph = ChunkGraph::build_net(
        p,
        mlp,
        c.net,
        dims,
        c.chunk,
        settings.policy.clone(),
        settings.limb_bits,
        settings.grouping,
    )?;
    let layouts = boundary_layouts(p, dims, cut)?;
    for n in &graph.nodes {
        if let Some(l) = layouts.get(&n.name)
            && (!matches!(n.kind, Kind::Input) || &n.layout != l)
        {
            return Err(statement(format!(
                "the boundary {} of {} for {}",
                n.name,
                n.layout.describe(),
                l.describe()
            )));
        }
    }
    Ok(graph)
}

// -------------------------------------------------------------------------------------
// the views of a run
// -------------------------------------------------------------------------------------

/// The shard of a run as an M9 run of its own: its training rows, its raw rows and
/// statistics, and its K test rows with their raw rows, the last K. Its preprocessing
/// proof is that of M9, unchanged (Decision 7 of `taco.md`). It carries no cache.
pub fn shard_run(run: &TacoRun, j: usize) -> Result<Run> {
    let shard = run
        .shards
        .get(j)
        .ok_or_else(|| statement(format!("no shard {j}")))?;
    let d = &run.dims;
    Ok(Run {
        name: format!("{} shard {j}", run.name),
        config_hash: run.config_hash.clone(),
        dims: crate::model::export::Dims {
            N: shard.meta.n,
            M: shard.meta.K,
            G: d.G,
            C: d.C,
            n_classes: d.n_classes,
            L: d.L,
        },
        train_features: shard.train_features.clone(),
        train_targets: shard.train_targets.clone(),
        test_features: shard.test_features.clone(),
        test_targets: shard.test_targets.clone(),
        column_embeddings: shard.column_embeddings.clone(),
        logits: IntTensor::new(vec![shard.meta.K, 0], vec![]),
        proba: IntTensor::new(vec![shard.meta.K, 0], vec![]),
        y_test: IntTensor::new(vec![shard.meta.K], vec![0; shard.meta.K]),
        cache_keys: Vec::new(),
        cache_values: Vec::new(),
        trace_a: Vec::new(),
        trace_b: Vec::new(),
        trace_tensors: Default::default(),
        prep: Some(shard.prep.clone()),
    })
}

/// The compressor's K test rows of a shard as the statement makes them: the features
/// of its last K training rows and the target `(2^f T, −2^13)` of its statistics.
pub fn test_rows(g: &Params, shard: &Shard, stats: &Stats) -> Result<(IntTensor, IntTensor)> {
    let n = shard.train_features.shape[0];
    let k = shard.meta.K;
    let (_, frac) = prep::input_format(g)?;
    let features = shard.train_features.slice(0, n - k, n);
    let row = [stats.test_target << frac, prep::NAN_CODE << frac];
    let targets = IntTensor::new(
        vec![k, 2],
        row.iter().copied().cycle().take(2 * k).collect(),
    );
    Ok((features, targets))
}

// -------------------------------------------------------------------------------------
// commitments and the statement
// -------------------------------------------------------------------------------------

/// `com_KVg_j`: the compressor's cache, every column of every block.
pub fn commit_compressor_cache<P: Pcs<F, EF>>(pcs: &P, cache: Tensor<F>) -> Result<Commitments<P>> {
    Commitments::of(pcs, "com_KVg", &[("cache".to_string(), cache)].into())
}

/// `com_Z_j`: the compressor's output on its K test rows.
pub fn commit_z<P: Pcs<F, EF>>(pcs: &P, z: Tensor<F>) -> Result<Commitments<P>> {
    Commitments::of(pcs, "com_Z", &[(Z.to_string(), z)].into())
}

fn com_kvg_committed<C: Clone>(g: &Params, sizes: Sizes, c: &C) -> Result<Committed<C>> {
    com_kv_committed(g, sizes.shard.n, sizes.shard.columns(), c)
}

fn com_z_committed<C: Clone>(g: &Params, sizes: Sizes, c: &C) -> Result<Committed<C>> {
    Ok(Committed {
        commitment: c.clone(),
        members: members(&[(Z.to_string(), sizes.z_layout(g)?)].into()),
    })
}

/// The digest of `com_KVg_0`, which binds the sizes of the compressor's cache.
pub fn com_kvg_digest<C: Serialize + Clone>(g: &Params, sizes: Sizes, c: &C) -> Result<[u8; 32]> {
    digest_of("com_KVg", &[com_kvg_committed(g, sizes, c)?])
}

/// The digest of `com_Z_0`, which binds K.
pub fn com_z_digest<C: Serialize + Clone>(g: &Params, sizes: Sizes, c: &C) -> Result<[u8; 32]> {
    digest_of("com_Z", &[com_z_committed(g, sizes, c)?])
}

/// What the statement digest binds.
struct Digests<'d> {
    checkpoint: &'d [u8; 32],
    com_r: &'d [u8; 32],
    sizes: Sizes,
    rate: (f64, usize),
    com_x: &'d [u8; 32],
    com_s: &'d [u8; 32],
    com_kvg: &'d [u8; 32],
    cuts: Cuts,
    bounds_g: &'d [u8; 32],
    com_z: &'d [u8; 32],
    bounds_f: &'d [u8; 32],
    com_kv: &'d [u8; 32],
}

/// The digest of the statement of one shard, each field prefixed by its length.
fn statement_digest(d: &Digests) -> [u8; 32] {
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    let s = d.sizes;
    field(b"zktfm TACO one-time phase, one shard");
    field(d.checkpoint);
    field(d.com_r);
    for x in [s.shard.n, s.shard.g, d.rate.1, 1, 0, s.shard.n, s.k, s.k] {
        field(&(x as u64).to_le_bytes());
    }
    field(&d.rate.0.to_bits().to_le_bytes());
    field(d.com_x);
    field(d.com_s);
    field(d.com_kvg);
    field(d.cuts.g.name().as_bytes());
    field(d.bounds_g);
    field(d.com_z);
    field(d.cuts.f.name().as_bytes());
    field(d.bounds_f);
    field(d.com_kv);
    ByteHash.hash_iter_slices([bytes.as_slice()])
}

/// A chunk's transcript: the statement, then the chunk.
fn transcript<P: Pcs<F, EF>>(pcs: &P, statement: &[u8; 32], c: TacoChunk) -> ProofTranscript {
    let mut t = pcs.transcript(b"zktfm-taco-offline");
    Transcript::<F, EF>::observe_label(&mut t, statement);
    Transcript::<F, EF>::observe_label(&mut t, c.label().as_bytes());
    t
}

/// The commitments a chunk may read, of the prover (`Known`) or of the verifier
/// (`Committed`). A prover of prepared chunks (`OneTime::load`) holds none of a
/// cache which none of its chunks reads.
struct Candidates<'a, T> {
    wg: &'a [T],
    wf: &'a [T],
    com_x: Option<&'a T>,
    com_s: Option<&'a T>,
    com_kvg: Option<&'a T>,
    com_z: Option<&'a T>,
    com_kv: Option<&'a T>,
    bounds_g: &'a [T],
    bounds_f: &'a [T],
}

/// The commitments a chunk reads, in the order of the prover and of the verifier:
/// the parts of its network's weights, and for the predictor the MLP's part of
/// `com_Wg` alone, whose other parts share their names with `com_Wf`'s; then
/// `com_X_0`, `com_S_0` and `com_KVg_0`, `com_Z_0`, `com_KV` and the boundaries of
/// its network, of these the ones the graph reads.
fn read_by<'a, T, C>(
    net: Net,
    graph: &Graph,
    c: Candidates<'a, T>,
    committed: impl Fn(&T) -> &Committed<C>,
) -> Vec<&'a T> {
    let mlp = |t: &T| {
        committed(t)
            .names()
            .all(|n| n.starts_with(&format!("{}.", crate::model::taco_export::MLP_SITE)))
    };
    let all: Vec<&'a T> = match net {
        Net::Predictor => {
            c.wf.iter()
                .chain(c.wg.iter().filter(|t| mlp(t)))
                .chain(c.com_z)
                .chain(c.com_kv)
                .chain(c.bounds_f)
                .collect()
        }
        _ => {
            c.wg.iter()
                .chain(c.com_x)
                .chain(c.com_s)
                .chain(c.com_kvg)
                .chain(c.com_z)
                .chain(c.bounds_g)
                .collect()
        }
    };
    all.into_iter()
        .filter(|t| reads(graph, committed(t)))
        .collect()
}

/// The prover's commitments after the passes: what every chunk reads. A prover of
/// prepared chunks (`load`) holds the caches and the boundaries its chunks read
/// alone, and of the others their commitments in `published`.
pub struct OneTime<P: Pcs<F, EF>> {
    pub sizes: Sizes,
    pub cuts: Cuts,
    /// What the verifier is given besides the chunks: the preprocessing proof of the
    /// shard (M9) and the prover's commitments.
    pub published: OneTimeProofOf<P>,
    /// What the preprocessing proof took, when this prover made it.
    pub prep_report: Option<PrepReport>,
    /// The commitments of the preprocessing, `com_X_0` and `com_S_0`.
    pub prep: PrepCommitments<P>,
    /// The shard's training rows, as committed under `com_X_0`.
    pub train: (IntTensor, IntTensor),
    /// The test rows, as the prover runs them.
    pub test: (IntTensor, IntTensor),
    pub cache_g: Cache,
    pub cache_g_tensor: Tensor<F>,
    pub com_kvg: Commitments<P>,
    pub bounds_g: BTreeMap<String, Tensor<F>>,
    pub com_bounds_g: Commitments<P>,
    pub z: IntTensor,
    pub com_z: Commitments<P>,
    pub cache_f: Cache,
    pub cache_f_tensor: Tensor<F>,
    pub com_kv: Commitments<P>,
    pub bounds_f: BTreeMap<String, Tensor<F>>,
    pub com_bounds_f: Commitments<P>,
    pub statement: [u8; 32],
    /// Whether the run's exports of each stage equal the passes: the compressor's
    /// cache and `Z`, the context and the predictor's cache.
    pub exported: Exported,
    /// The passes of the compressor, its test rows and the predictor, and the
    /// commitments.
    pub pass: Duration,
    pub commit: Duration,
}

/// Which exported outputs a run carries and the passes gave, bit for bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exported {
    pub compressor_cache: bool,
    pub z: bool,
    pub context: bool,
    pub cache: bool,
}

fn same(a: &Cache, keys: &[IntTensor], values: &[IntTensor]) -> bool {
    a.keys == keys && a.values == values
}

/// Shard 0 of a run as an M9 run and the sizes of the one-time phase on it; a run of
/// one shard is required (T3).
fn one_shard<P: Pcs<F, EF>>(
    run: &TacoRun,
    checkpoint: &super::taco::Checkpoint<P>,
) -> Result<(Run, Sizes)> {
    let view = shard_run(run, 0)?;
    let dims = QueryDims {
        n: view.dims.N,
        g: view.dims.G,
    };
    let sizes = Sizes::of(dims, checkpoint.rate.r, checkpoint.rate.n_max)?;
    let shard = &run.shards[0];
    if run.shards.len() != 1 || shard.meta.K != sizes.k || run.dims.K_tot != sizes.k {
        return Err(statement(format!(
            "a run of {} shards and K = {}, where one shard of K = {} is expected",
            run.shards.len(),
            shard.meta.K,
            sizes.k
        )));
    }
    Ok((view, sizes))
}

/// The shard's training rows and its test rows, the last K with the target of its
/// statistics, which must be the run's.
fn rows_of(
    g: &Params,
    shard: &Shard,
    stats: &Stats,
) -> Result<((IntTensor, IntTensor), (IntTensor, IntTensor))> {
    let train = (shard.train_features.clone(), shard.train_targets.clone());
    let test = test_rows(g, shard, stats)?;
    if test != (shard.test_features.clone(), shard.test_targets.clone()) {
        return Err(TabpfnError::Witness(
            "the run's test rows are not the shard's last K with its target".into(),
        ));
    }
    Ok((train, test))
}

impl<P: Pcs<F, EF>> OneTime<P> {
    /// The preprocessing proof of the shard, the passes of the compressor, of its
    /// test rows and of the predictor, and every commitment of the statement. A run
    /// of one shard is required (T3); the exported outputs it carries, the
    /// compressor's cache and `Z`, the context and the predictor's cache, are checked
    /// against the passes and recorded in `exported`.
    pub fn new(
        pcs: &P,
        params: &TacoParams,
        checkpoint: &super::taco::Checkpoint<P>,
        com_r: &Commitments<P>,
        run: &TacoRun,
        cuts: Cuts,
        settings: &Settings,
    ) -> Result<Self> {
        let (g, f) = (&params.g, &params.f);
        let (view, sizes) = one_shard(run, checkpoint)?;
        let (dims, shard) = (sizes.shard, &run.shards[0]);
        let (prep_proof, prep, prep_report) = prep::prove(pcs, g, com_r, &view, settings)?;
        crate::profile::stage("the preprocessing proof");
        let pass_start = Instant::now();
        let (train, test) = rows_of(g, shard, &prep.stats)?;
        let src = Source::Train {
            features: &train.0,
            targets: &train.1,
        };
        let pass_g = net_pass(g, Net::Compressor, &src, cuts.g)?;
        let z = {
            let mut sink = crate::model::NullSink;
            let mut ops = crate::model::Ops::new(g, &mut sink)?;
            crate::model::taco::compressor_rows(&mut ops, &pass_g.cache, &test.0, &test.1)?
        };
        let ctx = Source::Context { z: &z, mlp: g };
        let pass_f = net_pass(f, Net::Predictor, &ctx, cuts.f)?;
        let exported = Exported {
            compressor_cache: same(&pass_g.cache, &shard.cache_keys, &shard.cache_values),
            z: z == shard.z,
            context: super::chunk_advice::context_of(g, &z)? == run.context,
            cache: same(&pass_f.cache, &run.cache_keys, &run.cache_values),
        };
        let pass = pass_start.elapsed();
        crate::profile::stage("the passes of the compressor, its test rows and the predictor");
        let start_commit = Instant::now();
        let c = dims.columns();
        let cache_g_tensor = cache_tensor(&pass_g.cache.keys, &pass_g.cache.values, c)?;
        let com_kvg = commit_compressor_cache(pcs, cache_g_tensor.clone())?;
        let com_bounds_g = Commitments::apart(pcs, "boundaries g0", &pass_g.boundaries)?;
        let com_z = commit_z(pcs, z_tensor(&z)?)?;
        let cache_f_tensor = cache_tensor(&pass_f.cache.keys, &pass_f.cache.values, c)?;
        let com_kv = super::setup::commit_cache(pcs, cache_f_tensor.clone())?;
        let com_bounds_f = Commitments::apart(pcs, "boundaries f", &pass_f.boundaries)?;
        let statement = statement_digest(&Digests {
            checkpoint: &checkpoint.digest,
            com_r: &com_r.digest,
            sizes,
            rate: (checkpoint.rate.r, checkpoint.rate.n_max),
            com_x: &prep.com_x.digest,
            com_s: &prep.com_s.digest,
            com_kvg: &com_kvg.digest,
            cuts,
            bounds_g: &com_bounds_g.digest,
            com_z: &com_z.digest,
            bounds_f: &com_bounds_f.digest,
            com_kv: &com_kv.digest,
        });
        let commit = start_commit.elapsed();
        crate::profile::stage("the caches, Z and the boundaries committed");
        let published = OneTimeProof {
            prep: prep_proof,
            cuts,
            com_kvg: com_kvg.commitment().clone(),
            bounds_g: com_bounds_g.by_name(),
            com_z: com_z.commitment().clone(),
            com_kv: com_kv.commitment().clone(),
            bounds_f: com_bounds_f.by_name(),
            chunks: Vec::new(),
        };
        Ok(Self {
            sizes,
            cuts,
            published,
            prep_report: Some(prep_report),
            prep,
            train,
            test,
            cache_g: pass_g.cache,
            cache_g_tensor,
            com_kvg,
            bounds_g: pass_g.boundaries,
            com_bounds_g,
            z,
            com_z,
            cache_f: pass_f.cache,
            cache_f_tensor,
            com_kv,
            bounds_f: pass_f.boundaries,
            com_bounds_f,
            statement,
            exported,
            pass,
            commit,
        })
    }

    pub fn hex_statement(&self) -> String {
        hex(&self.statement)
    }

    /// The chunks of the statement, in order.
    pub fn chunks(&self, params: &TacoParams) -> Vec<TacoChunk> {
        chunks(params, self.sizes, self.cuts)
    }

    /// The graph of a chunk.
    pub fn graph(&self, params: &TacoParams, c: TacoChunk, settings: &Settings) -> Result<Graph> {
        chunk_graph(params, self.sizes, self.cuts, c, settings)
    }

    /// The witness of a chunk before its limbs and multiplicities.
    pub fn witness(
        &self,
        params: &TacoParams,
        c: TacoChunk,
        graph: &Graph,
        settings: &Settings,
    ) -> Result<Witness> {
        self.witness_of_rows(params, c, graph, settings, &self.test)
    }

    /// The witness of a chunk, the test rows being `test`: for the tests, a prover
    /// which runs other test rows than the statement's.
    #[doc(hidden)]
    pub fn witness_of_rows(
        &self,
        params: &TacoParams,
        c: TacoChunk,
        graph: &Graph,
        settings: &Settings,
        test: &(IntTensor, IntTensor),
    ) -> Result<Witness> {
        let (g, f) = (&params.g, &params.f);
        match (c.net, c.chunk) {
            (Net::Compressor, Chunk::Rows(_)) => rows_witness(
                graph,
                g,
                (&self.train.0, &self.train.1),
                (&test.0, &test.1),
                &self.prep.stats.tensor()?,
                (&self.cache_g, &self.cache_g_tensor),
                &z_tensor(&self.z)?,
                &settings.policy,
            ),
            (Net::Compressor, chunk) => net_witness(
                graph,
                g,
                Net::Compressor,
                &Source::Train {
                    features: &self.train.0,
                    targets: &self.train.1,
                },
                chunk,
                &self.bounds_g,
                &self.cache_g_tensor,
                &settings.policy,
            ),
            (Net::Predictor, chunk) => net_witness(
                graph,
                f,
                Net::Predictor,
                &Source::Context { z: &self.z, mlp: g },
                chunk,
                &self.bounds_f,
                &self.cache_f_tensor,
                &settings.policy,
            ),
            (Net::V2, _) => Err(statement("TabPFN v2 in TACO's one-time phase")),
        }
    }

    /// For the tests only: commit again to what the prover holds as it now is, and
    /// bind the statement to it, as a prover which changed it would publish.
    #[doc(hidden)]
    pub fn recommit(
        &mut self,
        pcs: &P,
        checkpoint: &super::taco::Checkpoint<P>,
        com_r: &Commitments<P>,
    ) -> Result<()> {
        self.com_kvg = commit_compressor_cache(pcs, self.cache_g_tensor.clone())?;
        self.com_bounds_g = Commitments::apart(pcs, "boundaries g0", &self.bounds_g)?;
        self.com_z = commit_z(pcs, z_tensor(&self.z)?)?;
        self.com_kv = super::setup::commit_cache(pcs, self.cache_f_tensor.clone())?;
        self.com_bounds_f = Commitments::apart(pcs, "boundaries f", &self.bounds_f)?;
        self.statement = statement_digest(&Digests {
            checkpoint: &checkpoint.digest,
            com_r: &com_r.digest,
            sizes: self.sizes,
            rate: (checkpoint.rate.r, checkpoint.rate.n_max),
            com_x: &self.prep.com_x.digest,
            com_s: &self.prep.com_s.digest,
            com_kvg: &self.com_kvg.digest,
            cuts: self.cuts,
            bounds_g: &self.com_bounds_g.digest,
            com_z: &self.com_z.digest,
            bounds_f: &self.com_bounds_f.digest,
            com_kv: &self.com_kv.digest,
        });
        self.published = OneTimeProof {
            prep: self.published.prep.clone(),
            cuts: self.cuts,
            com_kvg: self.com_kvg.commitment().clone(),
            bounds_g: self.com_bounds_g.by_name(),
            com_z: self.com_z.commitment().clone(),
            com_kv: self.com_kv.commitment().clone(),
            bounds_f: self.com_bounds_f.by_name(),
            chunks: Vec::new(),
        };
        Ok(())
    }

    /// The proof of a complete witness of a chunk.
    pub fn prove_witness(
        &self,
        pcs: &P,
        checkpoint: &super::taco::Checkpoint<P>,
        c: TacoChunk,
        graph: &Graph,
        witness: &Witness,
    ) -> Result<(ProofOf<P>, CostSheet)> {
        self.prove_from(pcs, checkpoint, c, graph, Proven::Of(witness))
    }

    /// The proof of a chunk from the values of every node of its graph, which
    /// `gkr::complete_values` gives: the proof of `prove_witness` on the committed
    /// tensors among them, which are not evaluated again.
    pub fn prove_evaluated(
        &self,
        pcs: &P,
        checkpoint: &super::taco::Checkpoint<P>,
        c: TacoChunk,
        graph: &Graph,
        values: &[Values],
    ) -> Result<(ProofOf<P>, CostSheet)> {
        self.prove_from(pcs, checkpoint, c, graph, Proven::Nodes(values))
    }

    fn prove_from(
        &self,
        pcs: &P,
        checkpoint: &super::taco::Checkpoint<P>,
        c: TacoChunk,
        graph: &Graph,
        from: Proven<'_>,
    ) -> Result<(ProofOf<P>, CostSheet)> {
        let mut t = transcript(pcs, &self.statement, c);
        let known = read_by(
            c.net,
            graph,
            Candidates {
                wg: com_w_parts(&checkpoint.com_wg.groups),
                wf: com_w_parts(&checkpoint.com_wf.groups),
                com_x: self.prep.com_x.groups.first(),
                com_s: self.prep.com_s.groups.first(),
                com_kvg: self.com_kvg.groups.first(),
                com_z: self.com_z.groups.first(),
                com_kv: self.com_kv.groups.first(),
                bounds_g: &self.com_bounds_g.groups,
                bounds_f: &self.com_bounds_f.groups,
            },
            |k: &Known<P>| &k.committed,
        );
        let values: Vec<&str> = super::offline::PUBLIC
            .iter()
            .copied()
            .filter(|n| graph.id(n).is_some())
            .collect();
        Ok(match from {
            Proven::Of(witness) => gkr::prove_with(graph, pcs, witness, &known, &values, &mut t)?,
            Proven::Nodes(nodes) => {
                gkr::prove_evaluated(graph, pcs, nodes, &known, &values, &mut t)?
            }
        })
    }

    /// The proof of one chunk and what it took.
    pub fn prove_chunk(
        &self,
        pcs: &P,
        params: &TacoParams,
        checkpoint: &super::taco::Checkpoint<P>,
        c: TacoChunk,
        settings: &Settings,
    ) -> Result<(ProofOf<P>, ChunkReport)> {
        let start = Instant::now();
        let graph = self.graph(params, c, settings)?;
        let graph_time = start.elapsed();
        crate::profile::stage("the graph of the chunk");
        let start = Instant::now();
        let given = self.witness(params, c, &graph, settings)?;
        let advice = start.elapsed();
        // The values of every node, from one evaluation, which the prover reads
        // (`offline::prove_chunk`).
        let start = Instant::now();
        let mut sheet = CostSheet::default();
        let values = gkr::complete_values(&graph, given, &mut sheet)?;
        let complete = start.elapsed();
        crate::profile::stage("complete");
        let start = Instant::now();
        let (proof, prover_sheet) = self.prove_evaluated(pcs, checkpoint, c, &graph, &values)?;
        let prove = start.elapsed();
        crate::profile::stage("prove");
        drop(values);
        crate::profile::stage("drop: the values");
        sheet.merge(&prover_sheet);
        let committed_entries = graph
            .nodes
            .iter()
            .filter(|n| n.kind.is_advice())
            .map(|n| n.layout.len())
            .sum();
        Ok((
            proof,
            ChunkReport {
                chunk: c.chunk,
                graph: graph_time,
                advice,
                complete,
                prove,
                sheet,
                committed_entries,
                pairs: pairs(&graph),
                nodes: graph.nodes.len(),
                constraints: graph.constraints.len(),
                sites: graph.sites.len(),
                instances: graph.logup.instances().len(),
            },
        ))
    }

    /// The proof of the statement from the proofs of its chunks.
    pub fn proof_of(&self, chunks: Vec<(TacoChunk, ProofOf<P>)>) -> OneTimeProofOf<P> {
        OneTimeProof {
            chunks,
            ..self.published.clone()
        }
    }
}

// -------------------------------------------------------------------------------------
// the prepared statement
// -------------------------------------------------------------------------------------

const STATEMENT_FILE: &str = "statement.json";
const CACHE_G_FILE: &str = "cache-g.bin";
const Z_FILE: &str = "z.bin";
const CACHE_F_FILE: &str = "cache-f.bin";

/// The file of a boundary of the compressor (`g0`) or of the predictor (`f`).
fn bound_file(net: Net, name: &str) -> String {
    match net {
        Net::Predictor => format!("f.{name}.bin"),
        _ => format!("g0.{name}.bin"),
    }
}

/// The statement of the one-time phase as `OneTime::save` writes it; the values are
/// in files beside it.
#[derive(Serialize, Deserialize)]
struct Prepared<T> {
    n: usize,
    g: usize,
    k: usize,
    checkpoint: String,
    com_r: String,
    /// The preprocessing proof and the prover's commitments, the cuts among them.
    published: T,
    statement: String,
    exported: Exported,
}

/// The first bytes of a file of integer tensors.
const INT_MAGIC: &[u8; 8] = b"zktfm\0I1";

/// Integer tensors in one file: `INT_MAGIC`, their number, then each as its rank, its
/// shape and its values, every number in 8 bytes, least significant first.
fn write_ints(path: &Path, ts: &[&IntTensor]) -> Result<()> {
    let words = 1 + ts
        .iter()
        .map(|t| 1 + t.shape.len() + t.data.len())
        .sum::<usize>();
    let mut bytes = Vec::with_capacity(8 + 8 * words);
    bytes.extend_from_slice(INT_MAGIC);
    bytes.extend_from_slice(&(ts.len() as u64).to_le_bytes());
    for t in ts {
        bytes.extend_from_slice(&(t.shape.len() as u64).to_le_bytes());
        for &d in &t.shape {
            bytes.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &v in &t.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).map_err(|e| io(path, e))
}

fn read_ints(path: &Path) -> Result<Vec<IntTensor>> {
    let bytes = std::fs::read(path).map_err(|e| io(path, e))?;
    let refuse =
        || TabpfnError::Prepared(format!("{}: not a file of integer tensors", path.display()));
    if bytes.len() < 16 || &bytes[..8] != INT_MAGIC || bytes.len() % 8 != 0 {
        return Err(refuse());
    }
    let words: Vec<u64> = bytes[8..]
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut at = 0;
    let mut next = |count: usize| -> Result<&[u64]> {
        let out = words.get(at..at + count).ok_or_else(refuse)?;
        at += count;
        Ok(out)
    };
    let count = usize::try_from(next(1)?[0]).map_err(|_| refuse())?;
    let mut out = Vec::new();
    for _ in 0..count {
        let rank = usize::try_from(next(1)?[0]).map_err(|_| refuse())?;
        let shape: Vec<usize> = next(rank)?.iter().map(|&d| d as usize).collect();
        let len = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(refuse)?;
        let data = next(len)?.iter().map(|&v| v as i64).collect();
        out.push(IntTensor::new(shape, data));
    }
    if at != words.len() {
        return Err(refuse());
    }
    Ok(out)
}

/// A cache from its file: its keys, then its values, `blocks` of each.
fn read_cache(path: &Path, blocks: usize) -> Result<Cache> {
    let mut ts = read_ints(path)?;
    if ts.len() != 2 * blocks {
        return Err(TabpfnError::Prepared(format!(
            "{}: {} tensors for a cache of {blocks} blocks",
            path.display(),
            ts.len()
        )));
    }
    let values = ts.split_off(blocks);
    Ok(Cache { keys: ts, values })
}

impl<P: Pcs<F, EF>> OneTime<P> {
    /// Write what the provers of the chunks share to `dir`, so that the preprocessing
    /// proof, the passes and the commitments are made once for all of them: the
    /// statement (`statement.json`, written last), i.e. the digests of the checkpoint
    /// and of `com_R`, the sizes, the preprocessing proof, the prover's commitments and
    /// the digest which binds them; and the values the chunks read beyond the run, the
    /// two caches, `Z` and every boundary, one file each. `load` reads it.
    pub fn save(
        &self,
        dir: &Path,
        checkpoint: &super::taco::Checkpoint<P>,
        com_r: &Commitments<P>,
    ) -> Result<()> {
        let missing = self.com_kvg.groups.is_empty()
            || self.com_kv.groups.is_empty()
            || self.bounds_g.len() != self.published.bounds_g.len()
            || self.bounds_f.len() != self.published.bounds_f.len();
        if missing {
            return Err(TabpfnError::Prepared(
                "the values of a cache or of some boundaries are not held".into(),
            ));
        }
        std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
        let (g, f) = (&self.cache_g, &self.cache_f);
        let ints: [(&str, Vec<&IntTensor>); 3] = [
            (CACHE_G_FILE, g.keys.iter().chain(&g.values).collect()),
            (Z_FILE, vec![&self.z]),
            (CACHE_F_FILE, f.keys.iter().chain(&f.values).collect()),
        ];
        ints.par_iter()
            .try_for_each(|(file, ts)| write_ints(&dir.join(file), ts))?;
        let bounds: Vec<(String, &Tensor<F>)> = self
            .bounds_g
            .iter()
            .map(|(n, t)| (bound_file(Net::Compressor, n), t))
            .chain(
                self.bounds_f
                    .iter()
                    .map(|(n, t)| (bound_file(Net::Predictor, n), t)),
            )
            .collect();
        bounds
            .par_iter()
            .try_for_each(|(file, t)| write_tensor(&dir.join(file), t))?;
        let prepared = Prepared {
            n: self.sizes.shard.n,
            g: self.sizes.shard.g,
            k: self.sizes.k,
            checkpoint: hex(&checkpoint.digest),
            com_r: hex(&com_r.digest),
            published: &self.published,
            statement: self.hex_statement(),
            exported: self.exported,
        };
        let path = dir.join(STATEMENT_FILE);
        let text = serde_json::to_vec(&prepared)
            .map_err(|e| TabpfnError::Prepared(format!("{}: {e}", path.display())))?;
        std::fs::write(&path, text).map_err(|e| io(&path, e))
    }

    /// What `save` wrote to `dir`, for a prover of the chunks of `graphs` alone, each
    /// with its network. The statement must be that of the checkpoint, `com_R`, the
    /// sizes of the run and the cuts, and its digest is recomputed from its
    /// commitments, `com_X_0` and `com_S_0` among them, which are made again from the
    /// run. `Z`, and the caches and the boundaries which the graphs read, are read and
    /// committed again, to open them, and the commitments, which are deterministic,
    /// must be the statement's. Nothing of the preprocessing proof or of the passes is
    /// run: the preprocessing proof is the statement's, which the verifier accepts.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        pcs: &P,
        params: &TacoParams,
        checkpoint: &super::taco::Checkpoint<P>,
        com_r: &Commitments<P>,
        run: &TacoRun,
        cuts: Cuts,
        dir: &Path,
        graphs: &[(Net, &Graph)],
    ) -> Result<Self> {
        let start = Instant::now();
        let (g, f) = (&params.g, &params.f);
        let other = |what: &str| TabpfnError::Prepared(format!("{}: {what}", dir.display()));
        let path = dir.join(STATEMENT_FILE);
        let text = std::fs::read(&path).map_err(|e| io(&path, e))?;
        let prepared: Prepared<OneTimeProofOf<P>> = serde_json::from_slice(&text)
            .map_err(|e| TabpfnError::Prepared(format!("{}: {e}", path.display())))?;
        let published = prepared.published;
        let (view, sizes) = one_shard(run, checkpoint)?;
        let (dims, ctx, shard) = (sizes.shard, sizes.context(), &run.shards[0]);
        if published.cuts != cuts
            || !published.chunks.is_empty()
            || (prepared.n, prepared.g, prepared.k) != (dims.n, dims.g, sizes.k)
        {
            return Err(other("other cuts or another training set"));
        }
        if prepared.checkpoint != hex(&checkpoint.digest) || prepared.com_r != hex(&com_r.digest) {
            return Err(other("another checkpoint or another com_R"));
        }
        let stats = prep::check_run(g, &view)?;
        let prep = PrepCommitments::with_stats(pcs, g, &view, stats)?;
        if prep.com_x.commitment() != &published.prep.com_x
            || prep.com_s.commitment() != &published.prep.com_s
        {
            return Err(other("com_X_0 or com_S_0 is not that of the run"));
        }
        let (train, test) = rows_of(g, shard, &prep.stats)?;
        let layouts_g = boundary_layouts(g, dims, cuts.g)?;
        let layouts_f = boundary_layouts(f, ctx, cuts.f)?;
        let bounds_g = digest_of(
            "boundaries g0",
            &boundary_groups(&layouts_g, &published.bounds_g)?,
        )?;
        let bounds_f = digest_of(
            "boundaries f",
            &boundary_groups(&layouts_f, &published.bounds_f)?,
        )?;
        let com_kvg_digest = com_kvg_digest(g, sizes, &published.com_kvg)?;
        let com_kv_digest = com_kv_digest(f, ctx.n, ctx.columns(), &published.com_kv)?;
        let statement = statement_digest(&Digests {
            checkpoint: &checkpoint.digest,
            com_r: &com_r.digest,
            sizes,
            rate: (checkpoint.rate.r, checkpoint.rate.n_max),
            com_x: &prep.com_x.digest,
            com_s: &prep.com_s.digest,
            com_kvg: &com_kvg_digest,
            cuts,
            bounds_g: &bounds_g,
            com_z: &com_z_digest(g, sizes, &published.com_z)?,
            bounds_f: &bounds_f,
            com_kv: &com_kv_digest,
        });
        if hex(&statement) != prepared.statement {
            return Err(other("the digest is not that of the commitments"));
        }
        crate::profile::stage("prepared: the statement, com_X_0 and com_S_0");
        let reads = |net: Net, name: &str| {
            graphs
                .iter()
                .any(|(n, graph)| *n == net && graph.id(name).is_some())
        };
        let z = match read_ints(&dir.join(Z_FILE))?.as_slice() {
            [z] => z.clone(),
            _ => return Err(other("Z is not one tensor")),
        };
        let z_values = z_tensor(&z)?;
        if z_values.layout() != &sizes.z_layout(g)? {
            return Err(other("Z is not of the statement's sizes"));
        }
        let com_z = commit_z(pcs, z_values)?;
        if com_z.commitment() != &published.com_z {
            return Err(other("Z is not the one committed"));
        }
        // A cache which no graph reads is left out, and its commitment, which the
        // statement binds, is the published one alone.
        let cache = |net: Net, file: &str, p: &Params, layout: Layout, label: &str| {
            let (committed, digest) = match net {
                Net::Predictor => (&published.com_kv, com_kv_digest),
                _ => (&published.com_kvg, com_kvg_digest),
            };
            if !reads(net, "cache") {
                let none = Cache {
                    keys: Vec::new(),
                    values: Vec::new(),
                };
                let unread = Commitments {
                    groups: Vec::new(),
                    digest,
                };
                return Ok((none, Tensor::zeros(Layout::new(&[])?), unread));
            }
            let ints = read_cache(&dir.join(file), p.arch.L)?;
            let values = cache_tensor(&ints.keys, &ints.values, dims.columns())?;
            if values.layout() != &layout {
                return Err(other(&format!("{label} is not of the statement's sizes")));
            }
            let named = [("cache".to_string(), values.clone())].into();
            let com = Commitments::of(pcs, label, &named)?;
            if com.commitment() != committed {
                return Err(other(&format!("{label} is not the one committed")));
            }
            Ok((ints, values, com))
        };
        let (cache_g, cache_g_tensor, com_kvg) = cache(
            Net::Compressor,
            CACHE_G_FILE,
            g,
            compressor_cache_layout(g, sizes)?,
            "com_KVg",
        )?;
        crate::profile::stage("prepared: Z and the compressor's cache");
        let (cache_f, cache_f_tensor, com_kv) = cache(
            Net::Predictor,
            CACHE_F_FILE,
            f,
            cache_layout(f, ctx.n, ctx.columns())?,
            "com_KV",
        )?;
        crate::profile::stage("prepared: the predictor's cache");
        // The boundaries the graphs read, committed apart under the digest of all.
        let bounds = |net: Net, layouts: &BTreeMap<String, Layout>, label: &str, digest| {
            let committed = match net {
                Net::Predictor => &published.bounds_f,
                _ => &published.bounds_g,
            };
            let read = read_groups(layouts, |n| reads(net, n));
            let tensors: BTreeMap<String, Tensor<F>> = read
                .par_iter()
                .map(|&(n, l)| {
                    let t = read_tensor(&dir.join(bound_file(net, n)), l.clone())?;
                    Ok((n.clone(), t))
                })
                .collect::<Result<_>>()?;
            let mut com = Commitments::apart(pcs, label, &tensors)?;
            com.digest = digest;
            if com
                .by_name()
                .iter()
                .any(|(n, c)| committed.get(n) != Some(c))
            {
                return Err(other("a boundary is not the one committed"));
            }
            Ok((tensors, com))
        };
        let (bounds_g, com_bounds_g) =
            bounds(Net::Compressor, &layouts_g, "boundaries g0", bounds_g)?;
        let (bounds_f, com_bounds_f) =
            bounds(Net::Predictor, &layouts_f, "boundaries f", bounds_f)?;
        crate::profile::stage("prepared: the boundaries read, committed");
        Ok(Self {
            sizes,
            cuts,
            published,
            prep_report: None,
            prep,
            train,
            test,
            cache_g,
            cache_g_tensor,
            com_kvg,
            bounds_g,
            com_bounds_g,
            z,
            com_z,
            cache_f,
            cache_f_tensor,
            com_kv,
            bounds_f,
            com_bounds_f,
            statement,
            exported: prepared.exported,
            pass: Duration::ZERO,
            commit: start.elapsed(),
        })
    }
}

/// What a chunk is proven from: its complete witness, or the values of every node.
enum Proven<'a> {
    Of(&'a Witness),
    Nodes(&'a [Values]),
}

/// The proof of the one-time phase of one shard: the preprocessing proof, which holds
/// `com_X_0` and `com_S_0`, the prover's other commitments, and one proof per chunk,
/// in the order of the statement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OneTimeProof<C, O> {
    pub prep: PrepProof<C, O>,
    pub cuts: Cuts,
    pub com_kvg: C,
    pub bounds_g: BTreeMap<String, C>,
    pub com_z: C,
    pub com_kv: C,
    pub bounds_f: BTreeMap<String, C>,
    pub chunks: Vec<(TacoChunk, Proof<C, O>)>,
}

pub type OneTimeProofOf<P> =
    OneTimeProof<<P as Pcs<F, EF>>::Commitment, <P as Pcs<F, EF>>::Opening>;

impl<C, O> OneTimeProof<C, O> {
    pub fn size<P: Pcs<F, EF, Commitment = C, Opening = O>>(&self, pcs: &P) -> gkr::ProofSize {
        let mut out = prep::proof_size(pcs, &self.prep);
        out.commitments += self
            .bounds_g
            .values()
            .chain(self.bounds_f.values())
            .chain([&self.com_kvg, &self.com_z, &self.com_kv])
            .map(|c| pcs.commitment_bytes(c))
            .sum::<usize>();
        for (_, p) in &self.chunks {
            let s = p.size(pcs);
            out.messages += s.messages;
            out.commitments += s.commitments;
            out.openings += s.openings;
        }
        out
    }
}

/// The proof of the whole one-time phase of one shard, every chunk in turn.
#[allow(clippy::type_complexity)]
pub fn prove<P: Pcs<F, EF>>(
    pcs: &P,
    params: &TacoParams,
    checkpoint: &super::taco::Checkpoint<P>,
    com_r: &Commitments<P>,
    run: &TacoRun,
    cuts: Cuts,
    settings: &Settings,
) -> Result<(OneTimeProofOf<P>, OneTime<P>, Vec<ChunkReport>)> {
    let one = OneTime::new(pcs, params, checkpoint, com_r, run, cuts, settings)?;
    let mut proofs = Vec::new();
    let mut reports = Vec::new();
    for c in one.chunks(params) {
        let (proof, report) = one.prove_chunk(pcs, params, checkpoint, c, settings)?;
        proofs.push((c, proof));
        reports.push(report);
    }
    Ok((one.proof_of(proofs), one, reports))
}

// -------------------------------------------------------------------------------------
// the verifier
// -------------------------------------------------------------------------------------

/// What the verifier of the one-time phase holds: the checkpoint, `com_Wg` and
/// `com_Wf` with the digests it trusts, and `com_R` with its digest, the sizes of the
/// training set and its schema.
#[derive(Clone, Debug)]
pub struct TrustedOneTime<C> {
    pub checkpoint: TrustedCheckpoint,
    pub com_wg: ComW<C>,
    pub com_wf: ComW<C>,
    pub raw: TrustedRaw<C>,
}

impl<C: Clone + Serialize> TrustedOneTime<C> {
    pub fn of<P: Pcs<F, EF, Commitment = C>>(
        checkpoint: &super::taco::Checkpoint<P>,
        com_r: &Commitments<P>,
        dims: QueryDims,
        schema: prep::Schema,
    ) -> Self {
        Self {
            checkpoint: TrustedCheckpoint::of(checkpoint),
            com_wg: ComW::of(&checkpoint.com_wg),
            com_wf: ComW::of(&checkpoint.com_wf),
            raw: TrustedRaw::of(com_r, dims, schema),
        }
    }
}

/// What the verifier of the one-time phase outputs: the digest of `com_KV`, which a
/// verifier of queries trusts with `com_Wf`, and `com_X_0` and `com_S_0` with their
/// digests, from which `query_stats` derives the statistics of the queries.
#[derive(Clone, Debug)]
pub struct OneTimeAccepted<C> {
    pub com_kv: C,
    pub com_kv_digest: [u8; 32],
    pub com_x: C,
    pub com_x_digest: [u8; 32],
    pub stats: TrustedStats<C>,
    pub sizes: Sizes,
    /// The statement digest the verifier recomputed, which every chunk's transcript
    /// began with.
    pub statement: [u8; 32],
}

impl<C: Clone> OneTimeAccepted<C> {
    /// What a verifier of queries trusts: `com_Wf` and this `com_KV`.
    pub fn trusted_queries(&self, com_wf: ComW<C>) -> super::Trusted<C> {
        super::Trusted {
            com_w: com_wf,
            com_kv: self.com_kv.clone(),
            com_kv_digest: self.com_kv_digest,
        }
    }

    /// The `com_Sq` a verifier of raw queries trusts, from the statistics in the clear:
    /// refused unless they are those of the accepted `com_S_0`.
    pub fn query_stats<P: Pcs<F, EF, Commitment = C>>(
        &self,
        pcs: &P,
        stats: &Stats,
    ) -> Result<super::taco::TrustedQueryStats<C>>
    where
        C: PartialEq,
    {
        super::taco::TrustedQueryStats::derive(
            pcs,
            &self.stats,
            self.sizes.shard,
            self.sizes.k,
            stats,
        )
    }
}

/// The statement a verifier accepts the chunks against: the digests recomputed from
/// what it trusts and from the prover's commitments, after the preprocessing proof.
pub struct OneTimeStatement<'t, C> {
    trusted: &'t TrustedOneTime<C>,
    sizes: Sizes,
    cuts: Cuts,
    com_x: C,
    com_s: C,
    com_kvg: C,
    com_z: C,
    com_kv: C,
    bounds_g: BTreeMap<String, C>,
    bounds_f: BTreeMap<String, C>,
    digest: [u8; 32],
    pub accepted: OneTimeAccepted<C>,
}

impl<'t, C: Clone + Serialize + PartialEq> OneTimeStatement<'t, C> {
    /// The statement of a proof: the checkpoint and its parts are the trusted ones,
    /// the sizes follow from N, r and `N_max`, the preprocessing proof is accepted
    /// against the trusted `com_R`, and every digest is recomputed.
    pub fn new<P: Pcs<F, EF, Commitment = C>>(
        pcs: &P,
        params: &TacoParams,
        trusted: &'t TrustedOneTime<C>,
        settings: &Settings,
        proof: &OneTimeProof<C, P::Opening>,
    ) -> Result<Self> {
        let (g, f) = (&params.g, &params.f);
        let cp = &trusted.checkpoint;
        cp.check_com_wf(f, &trusted.com_wf)?;
        if trusted.com_wg.digest() != cp.com_wg_digest {
            return Err(statement("com_Wg is not that of the trusted checkpoint"));
        }
        for (p, w) in [(g, &trusted.com_wg), (f, &trusted.com_wf)] {
            if com_w_digest(&pcs.describe(), p, w.commitments())? != w.digest() {
                return Err(statement(
                    "a parameter file and its com_W are not those of the trusted checkpoint",
                ));
            }
        }
        let sizes = Sizes::of(trusted.raw.dims, cp.rate.r, cp.rate.n_max)?;
        let accepted = prep::verify(pcs, g, &trusted.raw, settings, &proof.prep)?;
        let (dims, ctx) = (sizes.shard, sizes.context());
        let com_kvg = com_kvg_digest(g, sizes, &proof.com_kvg)?;
        let com_z = com_z_digest(g, sizes, &proof.com_z)?;
        let com_kv_digest = com_kv_digest(f, ctx.n, ctx.columns(), &proof.com_kv)?;
        let bounds = |p: &Params, d: QueryDims, cut: Cut, label: &str, m: &BTreeMap<String, C>| {
            digest_of(label, &boundary_groups(&boundary_layouts(p, d, cut)?, m)?)
        };
        let bounds_g = bounds(g, dims, proof.cuts.g, "boundaries g0", &proof.bounds_g)?;
        let bounds_f = bounds(f, ctx, proof.cuts.f, "boundaries f", &proof.bounds_f)?;
        let digest = statement_digest(&Digests {
            checkpoint: &cp.digest,
            com_r: &trusted.raw.com_r_digest,
            sizes,
            rate: (cp.rate.r, cp.rate.n_max),
            com_x: &accepted.com_x_digest,
            com_s: &accepted.stats.digest,
            com_kvg: &com_kvg,
            cuts: proof.cuts,
            bounds_g: &bounds_g,
            com_z: &com_z,
            bounds_f: &bounds_f,
            com_kv: &com_kv_digest,
        });
        Ok(Self {
            trusted,
            sizes,
            cuts: proof.cuts,
            com_x: accepted.com_x.clone(),
            com_s: accepted.stats.com_s.clone(),
            com_kvg: proof.com_kvg.clone(),
            com_z: proof.com_z.clone(),
            com_kv: proof.com_kv.clone(),
            bounds_g: proof.bounds_g.clone(),
            bounds_f: proof.bounds_f.clone(),
            digest,
            accepted: OneTimeAccepted {
                com_kv: proof.com_kv.clone(),
                com_kv_digest,
                com_x: accepted.com_x,
                com_x_digest: accepted.com_x_digest,
                stats: accepted.stats,
                sizes,
                statement: digest,
            },
        })
    }

    pub fn hex_digest(&self) -> String {
        self.digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The verifier's view of a chunk's graph: the commitments it reads, in the
    /// prover's order, and the public values it holds and evaluates itself, the
    /// selection of the column embeddings and the test rows' public target.
    fn public(&self, params: &TacoParams, c: TacoChunk, graph: &Graph) -> Result<Public<C>> {
        let (g, f) = (&params.g, &params.f);
        let (dims, ctx) = (self.sizes.shard, self.sizes.context());
        let wg = com_w_parts(&com_w_committed(g, self.trusted.com_wg.commitments())?).to_vec();
        let wf = com_w_parts(&com_w_committed(f, self.trusted.com_wf.commitments())?).to_vec();
        let bounds_g = boundary_groups(&boundary_layouts(g, dims, self.cuts.g)?, &self.bounds_g)?;
        let bounds_f = boundary_groups(&boundary_layouts(f, ctx, self.cuts.f)?, &self.bounds_f)?;
        let (com_x, com_s, com_kvg, com_z, com_kv) = (
            com_x_committed(g, dims, &self.com_x)?,
            prep::com_s_committed(dims, &self.com_s)?,
            com_kvg_committed(g, self.sizes, &self.com_kvg)?,
            com_z_committed(g, self.sizes, &self.com_z)?,
            com_kv_committed(f, ctx.n, ctx.columns(), &self.com_kv)?,
        );
        let groups = read_by(
            c.net,
            graph,
            Candidates {
                wg: &wg,
                wf: &wf,
                com_x: Some(&com_x),
                com_s: Some(&com_s),
                com_kvg: Some(&com_kvg),
                com_z: Some(&com_z),
                com_kv: Some(&com_kv),
                bounds_g: &bounds_g,
                bounds_f: &bounds_f,
            },
            |c: &Committed<C>| c,
        )
        .into_iter()
        .cloned()
        .collect();
        let net = if c.net == Net::Predictor { f } else { g };
        let mut values = BTreeMap::new();
        for (name, t) in [
            ("in.columns", column_selection(net, dims)?),
            (super::chunk::TEST_TARGET, test_target_tensor(g)?),
        ] {
            if let Ok(n) = graph.node(name) {
                values.insert(
                    name.to_string(),
                    Tensor::new(n.layout.clone(), t.evals().to_vec())?,
                );
            }
        }
        Ok(Public {
            groups,
            values,
            outputs: BTreeMap::new(),
        })
    }

    /// Accept the proof of one chunk of the statement.
    pub fn verify_chunk<P: Pcs<F, EF, Commitment = C>>(
        &self,
        pcs: &P,
        params: &TacoParams,
        settings: &Settings,
        c: TacoChunk,
        proof: &ProofOf<P>,
    ) -> Result<()> {
        if !chunks(params, self.sizes, self.cuts).contains(&c) {
            return Err(statement(format!(
                "{} is no chunk of the statement",
                c.label()
            )));
        }
        let graph = chunk_graph(params, self.sizes, self.cuts, c, settings)?;
        let public = self.public(params, c, &graph)?;
        let mut t = transcript(pcs, &self.digest, c);
        gkr::verify(&graph, pcs, &public, proof, &mut t)?;
        Ok(())
    }
}

/// Accept a proof of the one-time phase of one shard against the trusted checkpoint
/// and `com_R`: the preprocessing proof, then every chunk of the statement once, in
/// its order. The cuts are the proof's, which must be `expected` when given. Returns
/// what the verifiers of queries trust.
pub fn verify<P>(
    pcs: &P,
    params: &TacoParams,
    trusted: &TrustedOneTime<P::Commitment>,
    settings: &Settings,
    expected: Option<Cuts>,
    proof: &OneTimeProofOf<P>,
) -> Result<OneTimeAccepted<P::Commitment>>
where
    P: Pcs<F, EF> + Sync,
    P::Commitment: PartialEq + Send + Sync,
    P::Opening: Sync,
{
    if let Some(cuts) = expected
        && cuts != proof.cuts
    {
        return Err(statement(format!(
            "a proof cut by {} and {}, where {} and {} are expected",
            proof.cuts.g.name(),
            proof.cuts.f.name(),
            cuts.g.name(),
            cuts.f.name()
        )));
    }
    let s = OneTimeStatement::new(pcs, params, trusted, settings, proof)?;
    let expected = chunks(params, s.sizes, s.cuts);
    let given: Vec<TacoChunk> = proof.chunks.iter().map(|(c, _)| *c).collect();
    if given != expected {
        return Err(statement(format!(
            "{} chunks given for the {} of the statement",
            given.len(),
            expected.len()
        )));
    }
    // The chunks are independent once the statement is fixed.
    proof
        .chunks
        .par_iter()
        .try_for_each(|(c, p)| s.verify_chunk(pcs, params, settings, *c, p))?;
    Ok(s.accepted)
}

/// The layout of the compressor's cache, `com_KVg_0`.
pub fn compressor_cache_layout(g: &Params, sizes: Sizes) -> Result<Layout> {
    cache_layout(g, sizes.shard.n, sizes.shard.columns())
}
