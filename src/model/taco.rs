//! Integer TACO (`docs/taco.md`, Section 1) on the primitives of `ops` and the blocks
//! of `forward`, in the order of the calls of `qtab.taco`:
//!
//! - the compressor g on each shard: phase A on its n rows with the last block on
//!   every column (`compressor_phase_a`), then its K test rows against that cache on
//!   every column of every block, stopped before the head (`compressor_rows`), which
//!   gives `Z`, `(K, C, E)`;
//! - the residual MLP on each cell of the concatenated `Z` (`mlp`), which gives the
//!   context, the stream of the predictor's `K_tot` context rows;
//! - phase A of the predictor f from that stream, with no embedding
//!   (`phase_a_from_stream`), which gives the cache of a query, `com_KV`;
//! - a query: phase B of TabPFN v2 with the predictor's weights, unchanged.
//!
//! The compressor and the MLP run on `params_g`, the predictor on `params_f`. The
//! context crosses into the predictor as it is: both sides have a stream of 12
//! fractional bits (`t0.md`, Decision 10).

use std::time::{Duration, Instant};

use thiserror::Error;

use super::export::ExportError;
use super::forward::{
    Cache, attend_column, embed, feature_block, item_residual_and_mlp, phase_a_block, phase_b,
};
use super::ops::{ModelError, Ops, Result};
use super::taco_export::{MLP_IN, MLP_OUT, MLP_RESIDUAL, MLP_SITE, TacoParams, TacoRun};
use super::tensor::IntTensor;
use super::trace::NullSink;

fn cache_with_capacity(blocks: usize) -> Cache {
    Cache {
        keys: Vec::with_capacity(blocks),
        values: Vec::with_capacity(blocks),
    }
}

/// Phase A of the compressor on the n rows of a shard: phase A of TabPFN v2, but the
/// last block runs its feature attention on every column and keeps the keys and
/// values of every column (Decision 8 of `taco.md`). The cache is `(n, C, D)` in every
/// block.
pub fn compressor_phase_a(
    ops: &mut Ops,
    features: &IntTensor,
    targets: &IntTensor,
) -> Result<Cache> {
    let (blocks, head_dim) = (ops.params.arch.L, ops.params.arch.D);
    let mut x = embed(ops, features, targets)?;
    let mut cache = cache_with_capacity(blocks);
    for i in 0..blocks - 1 {
        let (next, keys, values) = phase_a_block(ops, i, &x)?;
        cache.keys.push(keys);
        cache.values.push(values);
        x = next.expect("a block before the last returns its stream");
    }
    let site = format!("block{}", blocks - 1);
    let x = feature_block(ops, &site, &x, false)?;
    let k_all = ops.linear(&format!("{site}.item.k"), &x)?;
    let v_all = ops.linear(&format!("{site}.item.v"), &x)?;
    cache.keys.push(k_all.slice(2, 0, head_dim));
    cache.values.push(v_all.slice(2, 0, head_dim));
    Ok(cache)
}

/// The item attention of test rows `x`, `(R, C, E)`, against the cache of one block,
/// column by column, through the output projection.
fn test_item_attention(
    ops: &mut Ops,
    site: &str,
    x: &IntTensor,
    keys: &IntTensor,
    values: &IntTensor,
) -> Result<IntTensor> {
    let heads = ops.params.arch.H;
    if keys.shape[1] != x.shape[1] || values.shape != keys.shape {
        return Err(ModelError::Shape(format!(
            "{site}: cache {:?} against {:?} tokens",
            keys.shape, x.shape
        )));
    }
    let q_all = ops.linear(&format!("{site}.item.q"), x)?;
    let test_site = format!("{site}.item.test");
    let (rows, dim) = (keys.shape[0], keys.shape[2]);
    let mut outputs = Vec::with_capacity(x.shape[1]);
    for c in 0..x.shape[1] {
        let q = q_all.select(1, c).heads(heads);
        let k = keys.slice(1, c, c + 1).reshape(vec![1, rows, dim]);
        let v = values.slice(1, c, c + 1).reshape(vec![1, rows, dim]);
        outputs.push(attend_column(ops, &test_site, &q, &k, &v)?);
    }
    ops.linear(&format!("{site}.item.out"), &IntTensor::stack(1, &outputs))
}

/// The compressor's K test rows against the cache of their shard: phase B on every
/// column of every block, stopped before the head. Returns `Z`, the stream after the
/// last block, `(K, C, E)`.
pub fn compressor_rows(
    ops: &mut Ops,
    cache: &Cache,
    features: &IntTensor,
    targets: &IntTensor,
) -> Result<IntTensor> {
    let blocks = ops.params.arch.L;
    if cache.keys.len() != blocks || cache.values.len() != blocks {
        return Err(ModelError::Shape(format!(
            "cache of {} blocks, expected {blocks}",
            cache.keys.len()
        )));
    }
    let mut x = embed(ops, features, targets)?;
    for i in 0..blocks {
        let site = format!("block{i}");
        x = feature_block(ops, &site, &x, false)?;
        let attn = test_item_attention(ops, &site, &x, &cache.keys[i], &cache.values[i])?;
        x = item_residual_and_mlp(ops, &site, &x, &attn)?;
    }
    Ok(x)
}

/// The residual MLP `z + W₂ GELU(W₁ z + b₁) + b₂` on each cell of `z`, `(R, C, E)`.
pub fn mlp(ops: &mut Ops, z: &IntTensor) -> Result<IntTensor> {
    let hidden = ops.linear(MLP_IN, z)?;
    let hidden = ops.gelu(MLP_SITE, &hidden)?;
    let out = ops.linear(MLP_OUT, &hidden)?;
    ops.add(MLP_RESIDUAL, z, &out)
}

/// Phase A of the predictor on its context rows, whose stream `x`, `(K_tot, C, E)`,
/// enters block 0 with no embedding. The last block keeps the target column only, as
/// in TabPFN v2, so that the cache has the layout of `com_KV`.
pub fn phase_a_from_stream(ops: &mut Ops, x: &IntTensor) -> Result<Cache> {
    let blocks = ops.params.arch.L;
    let mut cache = cache_with_capacity(blocks);
    let mut x = x.clone();
    for i in 0..blocks {
        let (next, keys, values) = phase_a_block(ops, i, &x)?;
        cache.keys.push(keys);
        cache.values.push(values);
        match next {
            Some(next) => x = next,
            None => break,
        }
    }
    Ok(cache)
}

/// What the compressor gives for one shard.
#[derive(Clone, Debug)]
pub struct ShardOutput {
    /// `(n, C, D)` in every block.
    pub cache: Cache,
    /// `(K, C, E)`.
    pub z: IntTensor,
}

/// The times of each stage of a forward pass.
#[derive(Clone, Debug, Default)]
pub struct TacoTimes {
    /// Phase A of the compressor, summed over the shards.
    pub compressor_a: Duration,
    /// The compressor's test rows, summed over the shards.
    pub compressor_rows: Duration,
    pub mlp: Duration,
    pub predictor_a: Duration,
    /// Phase B of the queries and their output softmax.
    pub queries: Duration,
}

impl TacoTimes {
    pub fn total(&self) -> Duration {
        self.compressor_a + self.compressor_rows + self.mlp + self.predictor_a + self.queries
    }
}

/// The integer TACO of a run, from its model inputs alone.
#[derive(Clone, Debug)]
pub struct TacoOutput {
    pub shards: Vec<ShardOutput>,
    /// `(K_tot, C, E)`.
    pub context: IntTensor,
    /// The predictor's cache, `com_KV`.
    pub cache: Cache,
    /// `(M, n_out)`.
    pub logits: IntTensor,
    /// `(M, n_classes)`, 16 fractional bits.
    pub proba: IntTensor,
    pub times: TacoTimes,
    /// The sites whose clamp changed a value, with the number changed, over the three
    /// networks; the scores among them are what a proof of the circuit, which does not
    /// clamp the scores, would refuse.
    pub clips: Vec<(String, usize)>,
}

fn clips_of(ops: &Ops, network: &str, into: &mut Vec<(String, usize)>) {
    for (key, stat) in &ops.stats {
        if stat.clips > 0 {
            into.push((format!("{network} {key}"), stat.clips));
        }
    }
}

/// Runs TACO on the model inputs of `run`: each shard's training and test rows, then
/// the query rows. Nothing the run exports as an output is read.
pub fn taco_forward(params: &TacoParams, run: &TacoRun) -> Result<TacoOutput> {
    let (g, f) = (&params.g, &params.f);
    let mut times = TacoTimes::default();
    let mut clips = Vec::new();
    let mut shards = Vec::with_capacity(run.shards.len());
    for (j, shard) in run.shards.iter().enumerate() {
        let mut sink = NullSink;
        let mut ops = Ops::new(g, &mut sink)?;
        let start = Instant::now();
        let cache = compressor_phase_a(&mut ops, &shard.train_features, &shard.train_targets)?;
        times.compressor_a += start.elapsed();
        let start = Instant::now();
        let z = compressor_rows(&mut ops, &cache, &shard.test_features, &shard.test_targets)?;
        times.compressor_rows += start.elapsed();
        clips_of(&ops, &format!("g/{j}"), &mut clips);
        shards.push(ShardOutput { cache, z });
    }

    let mut sink = NullSink;
    let mut ops = Ops::new(g, &mut sink)?;
    let start = Instant::now();
    let zs: Vec<&IntTensor> = shards.iter().map(|s| &s.z).collect();
    let context = mlp(&mut ops, &IntTensor::concat(0, &zs))?;
    times.mlp = start.elapsed();
    clips_of(&ops, "mlp", &mut clips);

    let mut sink = NullSink;
    let mut ops = Ops::new(f, &mut sink)?;
    let start = Instant::now();
    let cache = phase_a_from_stream(&mut ops, &context)?;
    times.predictor_a = start.elapsed();
    let start = Instant::now();
    let logits = phase_b(&mut ops, &cache, &run.test_features, &run.test_targets)?;
    let proba = ops.softmax("output", &logits.slice(1, 0, run.dims.n_classes))?;
    times.queries = start.elapsed();
    clips_of(&ops, "f", &mut clips);
    Ok(TacoOutput {
        shards,
        context,
        cache,
        logits,
        proba,
        times,
        clips,
    })
}

#[derive(Debug, Error)]
pub enum TacoError {
    #[error(transparent)]
    Export(#[from] ExportError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("{0} differs from the export{1}")]
    Differs(String, String),
}

fn compare(name: String, got: &IntTensor, want: &IntTensor) -> std::result::Result<(), TacoError> {
    if got == want {
        return Ok(());
    }
    let detail = if got.shape != want.shape {
        format!(": shape {:?}, expected {:?}", got.shape, want.shape)
    } else {
        let i = got
            .data
            .iter()
            .zip(&want.data)
            .position(|(a, b)| a != b)
            .unwrap();
        format!(
            ": first difference at flat index {i}, got {}, expected {}",
            got.data[i], want.data[i]
        )
    };
    Err(TacoError::Differs(name, detail))
}

fn compare_cache(
    name: &str,
    got: &Cache,
    keys: &[IntTensor],
    values: &[IntTensor],
) -> std::result::Result<(), TacoError> {
    if got.keys.len() != keys.len() || got.values.len() != values.len() {
        return Err(TacoError::Differs(
            format!("{name} cache"),
            format!(": {} blocks, expected {}", got.keys.len(), keys.len()),
        ));
    }
    for (i, (k, v)) in got.keys.iter().zip(&got.values).enumerate() {
        compare(format!("{name} keys of block {i}"), k, &keys[i])?;
        compare(format!("{name} values of block {i}"), v, &values[i])?;
    }
    Ok(())
}

/// TACO on the model inputs of `run`, against everything the run exports as an
/// output: each shard's cache and `Z`, the context, the predictor's cache, the logits
/// and the probabilities, bit for bit.
pub fn check_taco_run(
    params: &TacoParams,
    run: &TacoRun,
) -> std::result::Result<TacoOutput, TacoError> {
    run.check_against(params)?;
    let out = taco_forward(params, run)?;
    for (j, (got, shard)) in out.shards.iter().zip(&run.shards).enumerate() {
        compare_cache(
            &format!("shard {j} compressor"),
            &got.cache,
            &shard.cache_keys,
            &shard.cache_values,
        )?;
        compare(format!("shard {j} Z"), &got.z, &shard.z)?;
    }
    compare("context".into(), &out.context, &run.context)?;
    compare_cache("predictor", &out.cache, &run.cache_keys, &run.cache_values)?;
    compare("logits".into(), &out.logits, &run.logits)?;
    compare("probabilities".into(), &out.proba, &run.proba)?;
    Ok(out)
}
