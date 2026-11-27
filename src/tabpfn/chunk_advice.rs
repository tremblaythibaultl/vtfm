//! The witness of a chunk of phase A (plan, Section 7, M6), from the model.
//!
//! A pass of phase A over the training rows gives the cache and the boundaries of a
//! cut, the tensors which a chunk produces and another reads; it runs through
//! `model::forward` with a sink which keeps those only. The witness of a chunk then
//! runs the model on that chunk alone, from the stream or the boundaries it starts
//! from, with a sink which keeps its traced tensors, and derives the advice from them
//! as the witness of a query does (`advice`): the quotients, exponentials, attention
//! outputs, GELU and LayerNorm outputs which the model outputs, and beside them, in
//! integers and checked against those outputs, the remainders, maxima, exponential
//! remainders, selects, division remainders and LayerNorm witnesses which it drops.
//! The scores are recomputed from the quotients of the queries and keys and checked
//! against the model's, which clamps them. Nothing is computed in floating point.
//!
//! The chunks of TACO's one-time phase (`t3.md`) are those of phase A from another
//! source (`Source`): the compressor's from the training rows of its shard, its last
//! block on every column, and the predictor's from the context, the MLP of `params_g`
//! on `com_Z`, whose advice is made under `params_g` and joined to the chunk's. The
//! compressor's K test rows have a witness of their own (`rows_witness`).

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::advice::{Advice, Capture, Keep, differs, fill_committed};
use super::chunk::{Chunk, Cut, Net, TEST_TARGET, Z, boundary_layouts, stream_name};
use super::query::QueryDims;
use super::setup::param_tensors;
use super::{Result, TabpfnError};
use crate::gkr::{CommitPolicy, Graph, Witness};
use crate::model::taco::{compressor_phase_a, compressor_rows, phase_a_from_stream};
use crate::model::taco_export::{MLP_IN, MLP_OUT, MLP_RESIDUAL, MLP_SITE};
use crate::model::{
    Cache, IntTensor, Ops, Params, Run, attend_column, embed, feature_block, item_residual_and_mlp,
    phase_a, phase_a_block,
};
use crate::poly::{F, Tensor};

/// The sizes of the training set of a run.
pub fn train_dims(run: &Run) -> QueryDims {
    QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    }
}

/// What a pass of phase A gives the prover of a cut: the cache, and the boundaries by
/// name, under the layouts of `chunk::boundary_layouts`.
pub struct Pass {
    pub cache: Cache,
    pub boundaries: BTreeMap<String, Tensor<F>>,
    /// Whether the run carries a cache, which the pass's must then equal bit for bit.
    pub exported: bool,
}

/// `(N, C, E)` to the per-column `(H, N, D)` of column `c`.
fn column_heads(t: &IntTensor, c: usize, heads: usize) -> IntTensor {
    t.select(1, c).heads(heads)
}

/// What a pass of phase A keeps of its trace for the boundaries of a cut.
fn keep_of(cut: Cut) -> Keep {
    match cut {
        Cut::None => Box::new(|_, _| false),
        Cut::Block => Box::new(|key, _| key.ends_with(".norm3:layernorm")),
        Cut::Column => Box::new(|key, _| {
            key.ends_with(".norm3:layernorm")
                || key.ends_with(".norm1:layernorm")
                || key.ends_with(".item.q:linear")
                || key.ends_with(".item.k:linear")
                || key.ends_with(".item.v:linear")
                || key.ends_with(".item.train:attend")
        }),
    }
}

/// Phase A over the training rows of a run, keeping the cache and the boundaries of
/// the cut. When the run carries a cache, the pass's must be it, bit for bit.
pub fn phase_a_pass(params: &Params, run: &Run, cut: Cut) -> Result<Pass> {
    let mut trace = Capture::keeping(keep_of(cut));
    let start = std::time::Instant::now();
    let cache = {
        let mut ops = Ops::new(params, &mut trace)?;
        let cache = phase_a(&mut ops, &run.train_features, &run.train_targets)?;
        ops.times.add("total", start);
        ops.times.print("pass");
        cache
    };
    crate::profile::stage("pass: the model");
    let exported = !run.cache_keys.is_empty();
    if exported && (cache.keys != run.cache_keys || cache.values != run.cache_values) {
        return Err(differs("the cache of phase A from the export's"));
    }
    Ok(Pass {
        boundaries: boundaries_of(&trace, params, train_dims(run), cut)?,
        cache,
        exported,
    })
}

/// What a chunk of the one-time phase reads besides the boundaries and the cache.
#[derive(Clone, Copy)]
pub enum Source<'r> {
    /// The training rows of `com_X`: TabPFN v2's, or the compressor's shard's.
    Train {
        features: &'r IntTensor,
        targets: &'r IntTensor,
    },
    /// The predictor's context: `com_Z`, `(K_tot, C, E)`, under the MLP of `mlp`.
    Context { z: &'r IntTensor, mlp: &'r Params },
}

impl Source<'_> {
    /// The sizes of the rows of the source.
    pub fn dims(&self) -> QueryDims {
        let t = match self {
            Source::Train { features, .. } => features.shape[1],
            Source::Context { z, .. } => z.shape[1] - 1,
        };
        let n = match self {
            Source::Train { features, .. } => features.shape[0],
            Source::Context { z, .. } => z.shape[0],
        };
        QueryDims { n, g: t }
    }
}

/// The predictor's context from `com_Z` (`model::taco::mlp`), under `params_g`.
pub fn context_of(mlp: &Params, z: &IntTensor) -> Result<IntTensor> {
    let mut trace = Capture::keeping(Box::new(|_, _| false));
    let mut ops = Ops::new(mlp, &mut trace)?;
    Ok(crate::model::taco::mlp(&mut ops, z)?)
}

/// Phase A of a network of TACO from its source, keeping the cache and the boundaries
/// of the cut: the compressor's with its last block on every column, or the
/// predictor's from the context.
pub fn net_pass(params: &Params, net: Net, src: &Source, cut: Cut) -> Result<Pass> {
    let mut trace = Capture::keeping(keep_of(cut));
    let start = std::time::Instant::now();
    let cache = {
        let mut ops = Ops::new(params, &mut trace)?;
        let cache = match (net, src) {
            (Net::V2, Source::Train { features, targets }) => phase_a(&mut ops, features, targets)?,
            (Net::Compressor, Source::Train { features, targets }) => {
                compressor_phase_a(&mut ops, features, targets)?
            }
            (Net::Predictor, Source::Context { z, mlp }) => {
                phase_a_from_stream(&mut ops, &context_of(mlp, z)?)?
            }
            _ => {
                return Err(TabpfnError::Statement(format!(
                    "the {} network from another source",
                    net.name()
                )));
            }
        };
        ops.times.add("total", start);
        ops.times.print("pass");
        cache
    };
    crate::profile::stage("pass: the model");
    Ok(Pass {
        boundaries: boundaries_of(&trace, params, src.dims(), cut)?,
        cache,
        exported: false,
    })
}

/// The boundaries of a cut from the trace of a pass of phase A.
fn boundaries_of(
    trace: &Capture,
    params: &Params,
    dims: QueryDims,
    cut: Cut,
) -> Result<BTreeMap<String, Tensor<F>>> {
    let a = &params.arch;
    let layouts = boundary_layouts(params, dims, cut)?;
    let mut ints: BTreeMap<String, IntTensor> = BTreeMap::new();
    for i in 1..a.L {
        if cut != Cut::None {
            ints.insert(
                stream_name(i),
                trace.whole(&format!("block{}.norm3:layernorm", i - 1))?,
            );
        }
    }
    if cut == Cut::Column {
        for i in 0..a.L - 1 {
            let site = format!("block{i}");
            ints.insert(
                format!("{site}.x1"),
                trace.whole(&format!("{site}.norm1:layernorm"))?,
            );
            let attend = trace.all(&format!("{site}.item.train:attend"))?;
            for (part, key) in [("q", "item.q"), ("k", "item.k"), ("v", "item.v")] {
                let t = trace.whole(&format!("{site}.{key}:linear"))?;
                for c in 0..dims.columns() {
                    ints.insert(format!("{site}.item.{part}.c{c}"), column_heads(&t, c, a.H));
                }
            }
            for (c, y) in attend.iter().enumerate() {
                ints.insert(format!("{site}.item.y.c{c}"), y.clone());
            }
        }
    }
    let named: Vec<(&String, &crate::poly::Layout)> = layouts.iter().collect();
    let boundaries: BTreeMap<String, Tensor<F>> = named
        .par_iter()
        .map(|&(name, layout)| {
            let t = ints
                .get(name)
                .ok_or_else(|| TabpfnError::Witness(format!("no boundary {name}")))?;
            let names: Vec<&str> = layout.axes().iter().map(|x| x.name.as_str()).collect();
            let t = Tensor::<F>::from_int(&names, t)?;
            if t.layout() != layout {
                return Err(TabpfnError::Witness(format!(
                    "the boundary {name} of {} for {}",
                    t.layout().describe(),
                    layout.describe()
                )));
            }
            Ok((name.clone(), t))
        })
        .collect::<Result<_>>()?;
    drop(ints);
    crate::profile::stage("pass: the boundaries as tensors");
    Ok(boundaries)
}

/// The inputs of `com_X`: the features `(row, group, feature)` and the targets
/// `(row, target)` of the training rows.
pub fn input_tensors(run: &Run) -> Result<BTreeMap<String, Tensor<F>>> {
    inputs_of(&run.train_features, &run.train_targets)
}

/// The inputs of `com_X` of the features and the targets of training rows.
pub fn inputs_of(features: &IntTensor, targets: &IntTensor) -> Result<BTreeMap<String, Tensor<F>>> {
    Ok([
        (
            "in.features".to_string(),
            Tensor::<F>::from_int(&["row", "group", "feature"], features)?,
        ),
        (
            "in.targets".to_string(),
            Tensor::<F>::from_int(&["row", "target"], targets)?,
        ),
    ]
    .into())
}

/// The public part of the target of the compressor's test rows, `(0, −2^13)`, beside
/// the T of `com_S`.
pub fn test_target_tensor(params: &Params) -> Result<Tensor<F>> {
    let (_, frac) = super::prep::input_format(params)?;
    Ok(Tensor::<F>::from_int(
        &["target"],
        &IntTensor::new(vec![2], vec![0, super::prep::NAN_CODE << frac]),
    )?)
}

/// `com_Z`, `(row, column, lane)`.
pub fn z_tensor(z: &IntTensor) -> Result<Tensor<F>> {
    Ok(Tensor::<F>::from_int(&["row", "column", "lane"], z)?)
}

/// The public selection of the first `G` rows of the column embeddings on the `C`
/// columns, which the verifier commits itself.
pub fn column_selection(params: &Params, dims: QueryDims) -> Result<Tensor<F>> {
    let (c, groups) = (dims.columns(), params.arch.max_groups);
    let mut select = vec![0i64; c * groups];
    for k in 0..dims.g {
        select[k * groups + k] = 1;
    }
    Ok(Tensor::<F>::from_int(
        &["column", "group"],
        &IntTensor::new(vec![c, groups], select),
    )?)
}

fn boundary(boundaries: &BTreeMap<String, Tensor<F>>, name: &str) -> Result<IntTensor> {
    Ok(boundaries
        .get(name)
        .ok_or_else(|| TabpfnError::Witness(format!("no boundary {name}")))?
        .to_int()?)
}

/// The raw products `q · kᵀ` of `(B, S, D)` queries and `(B, K, D)` keys against the
/// model's scores `(B, S, K)`, clamped to a width no product reaches
/// (`model::widths`): equal on every input.
fn check_scores(site: &str, q: &IntTensor, k: &IntTensor, scores: &IntTensor) -> Result<()> {
    let (b, s, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let keys = k.shape[1];
    if k.shape != [b, keys, d] || scores.shape != [b, s, keys] {
        return Err(differs(&format!("{site}: the shapes of the scores")));
    }
    let ok = (0..b * s).into_par_iter().all(|bs| {
        let (bb, i) = (bs / s, bs % s);
        let qi = &q.data[(bb * s + i) * d..(bb * s + i + 1) * d];
        (0..keys).all(|j| {
            let kj = &k.data[(bb * keys + j) * d..(bb * keys + j + 1) * d];
            let v: i64 = qi.iter().zip(kj).map(|(x, y)| x * y).sum();
            v == scores.data[(bb * s + i) * keys + j]
        })
    });
    if ok {
        Ok(())
    } else {
        Err(differs(&format!("{site}: the scores")))
    }
}

/// `(H, R, K)` per call, head `h` of each stacked into `(Σ R, K)`, copied in parallel.
fn head_rows(parts: &[IntTensor], h: usize) -> IntTensor {
    let block = |p: &IntTensor| p.len() / p.shape[0];
    let total: usize = parts.iter().map(block).sum();
    let last = parts[0].last_dim();
    let mut data = vec![0i64; total];
    let mut rest = &mut data[..];
    let mut dst = Vec::with_capacity(parts.len());
    for p in parts {
        let (d, tail) = rest.split_at_mut(block(p));
        dst.push((d, p));
        rest = tail;
    }
    dst.into_par_iter().for_each(|(d, p)| {
        let n = d.len();
        d.par_chunks_mut(1 << 16)
            .zip(p.data[h * n..(h + 1) * n].par_chunks(1 << 16))
            .for_each(|(o, i)| o.copy_from_slice(i));
    });
    IntTensor::new(vec![total / last, last], data)
}

/// `(B, R, K)` of one batch `b` per call, stacked into `(Σ R, K)`.
fn rows(parts: &[IntTensor]) -> IntTensor {
    let refs: Vec<&IntTensor> = parts.iter().collect();
    let t = IntTensor::concat(0, &refs);
    let last = t.last_dim();
    let n = t.len() / last;
    t.reshape(vec![n, last])
}

const STREAM: [&str; 3] = ["row", "column", "lane"];

/// The advice of the embedding: the quotients and remainders of the two linear
/// layers of the inputs.
fn embed_advice(adv: &mut Advice, features: &IntTensor, targets: &IntTensor) -> Result<()> {
    let (n, g) = (features.shape[0], features.shape[1]);
    let all: Vec<usize> = (0..n * g).collect();
    let xf = adv.trace.whole("embed.features:linear")?;
    adv.linear(
        "embed.features",
        features,
        &["row", "group", "lane"],
        None,
        &xf,
        &all,
    )?;
    let xt = adv.trace.whole("embed.target:linear")?;
    let all: Vec<usize> = (0..n).collect();
    adv.linear("embed.target", targets, &["row", "lane"], None, &xt, &all)?;
    Ok(())
}

/// The advice of the feature attention of block `i` on the stream `x`, its
/// residual and its first LayerNorm, whose output it returns.
fn feature_advice(adv: &mut Advice, i: usize, x: &IntTensor, last: bool) -> Result<IntTensor> {
    let a = adv.params.arch.clone();
    let fs = format!("block{i}.feature");
    let (n, c) = (x.shape[0], x.shape[1]);
    let x_q = if last {
        x.slice(1, c - 1, c)
    } else {
        x.clone()
    };
    let queries = x_q.shape[1];
    let rows_q: Vec<usize> = (0..n * queries).collect();
    let rows_k: Vec<usize> = (0..n * c).collect();
    let qm = adv.trace.whole(&format!("{fs}.q:linear"))?;
    let q = adv.linear(&format!("{fs}.q"), &x_q, &STREAM, None, &qm, &rows_q)?;
    let km = adv.trace.whole(&format!("{fs}.k:linear"))?;
    let kcol = ["row", "kcol", "lane"];
    let k = adv.linear(&format!("{fs}.k"), x, &kcol, None, &km, &rows_k)?;
    let vm = adv.trace.whole(&format!("{fs}.v:linear"))?;
    let v = adv.linear(&format!("{fs}.v"), x, &kcol, None, &vm, &rows_k)?;
    // (N, H, S, D): one batch per (row, head).
    let (qh, kh, vh) = (q.heads(a.H), k.heads(a.H), v.heads(a.H));
    let scores = adv.trace.whole(&format!("{fs}:scores"))?;
    let flat = |t: &IntTensor| {
        let (s, d) = (t.shape[2], t.shape[3]);
        t.clone().reshape(vec![n * a.H, s, d])
    };
    check_scores(&fs, &flat(&qh), &flat(&kh), &flat(&scores))?;
    let e = adv.trace.whole(&format!("{fs}:softmax"))?;
    let y = adv.trace.whole(&format!("{fs}:attend"))?;
    for h in 0..a.H {
        let sh = scores.select(1, h).reshape(vec![n * queries, c]);
        let eh = e.select(1, h).reshape(vec![n * queries, c]);
        let yh = y.select(1, h).reshape(vec![n * queries, a.D]);
        let values: Vec<IntTensor> = (0..n).map(|r| vh.select(0, r).select(0, h)).collect();
        adv.attention(
            &format!("{fs}.h{h}"),
            &fs,
            &sh,
            &eh,
            &values,
            &yh,
            ["row", "column", "kcol"],
            [n, queries],
        )?;
    }
    let merged = y.merge_heads();
    let om = adv.trace.whole(&format!("{fs}.out:linear"))?;
    adv.linear(&format!("{fs}.out"), &merged, &STREAM, None, &om, &rows_q)?;
    let sum = adv.trace.whole(&format!("{fs}.residual:add"))?;
    let x1 = adv.trace.whole(&format!("block{i}.norm1:layernorm"))?;
    adv.layernorm_on(
        &format!("block{i}.norm1"),
        &sum,
        &x1,
        &["row", "column"],
        &[n, queries],
    )?;
    Ok(x1)
}

/// The advice of the queries, keys and values of the item attention of block `i`,
/// none for the queries in the last block; their quotients `(N, C, E)`.
fn qkv_advice(
    adv: &mut Advice,
    i: usize,
    x1: &IntTensor,
    last: bool,
) -> Result<(Option<IntTensor>, IntTensor, IntTensor)> {
    let site = format!("block{i}.item");
    let all: Vec<usize> = (0..x1.shape[0] * x1.shape[1]).collect();
    let mut out = Vec::with_capacity(3);
    for part in ["q", "k", "v"] {
        if last && part == "q" {
            out.push(None);
            continue;
        }
        let m = adv.trace.whole(&format!("{site}.{part}:linear"))?;
        out.push(Some(adv.linear(
            &format!("{site}.{part}"),
            x1,
            &STREAM,
            None,
            &m,
            &all,
        )?));
    }
    let v = out.pop().unwrap().unwrap();
    let k = out.pop().unwrap().unwrap();
    Ok((out.pop().unwrap(), k, v))
}

/// The traced calls of the item attention of block `i`, one per column: the scores,
/// the exponentials and the outputs, `(H, N, ·)` each.
type Calls = (Vec<IntTensor>, Vec<IntTensor>, Vec<IntTensor>);

fn item_calls(adv: &mut Advice, i: usize) -> Result<Calls> {
    let it = format!("block{i}.item.train");
    Ok((
        adv.trace.take(&format!("{it}:scores"))?,
        adv.trace.take(&format!("{it}:softmax"))?,
        adv.trace.take(&format!("{it}:attend"))?,
    ))
}

/// The advice of the item attention of block `i` under the cut by blocks: one
/// attention per head, batched over the columns.
fn item_advice_heads(
    adv: &mut Advice,
    i: usize,
    (q, k, v): (&IntTensor, &IntTensor, &IntTensor),
    (scores, e, y): (&[IntTensor], &[IntTensor], &[IntTensor]),
) -> Result<()> {
    let a = adv.params.arch.clone();
    let it = format!("block{i}.item.train");
    let (n, c) = (q.shape[0], q.shape[1]);
    if scores.len() != c {
        return Err(differs(&format!("{it}: the number of columns")));
    }
    for (col, s) in scores.iter().enumerate() {
        check_scores(
            &it,
            &column_heads(q, col, a.H),
            &column_heads(k, col, a.H),
            s,
        )?;
    }
    // The scores, exponentials, values and outputs of each head, one head at a time:
    // a copy of a sixth of the pairs, made in parallel, and dropped before the next.
    for h in 0..a.H {
        let values: Vec<IntTensor> = (0..c)
            .map(|col| column_heads(v, col, a.H).select(0, h))
            .collect();
        let (scores, e, y) = (head_rows(scores, h), head_rows(e, h), head_rows(y, h));
        adv.attention(
            &format!("{it}.h{h}"),
            &it,
            &scores,
            &e,
            &values,
            &y,
            ["column", "row", "key"],
            [c, n],
        )?;
    }
    Ok(())
}

/// The advice of the item attention of column `c` of block `i`, batched over the
/// heads, from its queries, keys and values `(H, N, D)`.
fn item_advice_column(
    adv: &mut Advice,
    i: usize,
    c: usize,
    (q, k, v): (&IntTensor, &IntTensor, &IntTensor),
    (scores, e, y): (&IntTensor, &IntTensor, &IntTensor),
) -> Result<()> {
    let a = adv.params.arch.clone();
    let it = format!("block{i}.item.train");
    let n = q.shape[1];
    check_scores(&it, q, k, scores)?;
    let values: Vec<IntTensor> = (0..a.H).map(|h| v.select(0, h)).collect();
    adv.attention(
        &format!("{it}.c{c}"),
        &it,
        &scores.clone().reshape(vec![a.H * n, n]),
        &e.clone().reshape(vec![a.H * n, n]),
        &values,
        &y.clone().reshape(vec![a.H * n, a.D]),
        ["head", "row", "key"],
        [a.H, n],
    )
}

/// The advice of the rest of block `i` from the attention outputs merged `(N, C, E)`:
/// the output projection, the second LayerNorm, the MLP and the third LayerNorm.
fn post_advice(adv: &mut Advice, i: usize, attn: &IntTensor) -> Result<()> {
    let site = format!("block{i}");
    let (n, c) = (attn.shape[0], attn.shape[1]);
    let all: Vec<usize> = (0..n * c).collect();
    let tok = ["row", "column"];
    let om = adv.trace.whole(&format!("{site}.item.out:linear"))?;
    adv.linear(&format!("{site}.item.out"), attn, &STREAM, None, &om, &all)?;
    let sum = adv.trace.whole(&format!("{site}.item.residual:add"))?;
    let x2 = adv.trace.whole(&format!("{site}.norm2:layernorm"))?;
    adv.layernorm_on(&format!("{site}.norm2"), &sum, &x2, &tok, &[n, c])?;
    let um = adv.trace.whole(&format!("{site}.mlp.in:linear"))?;
    let hidden = ["row", "column", "hidden"];
    adv.linear(&format!("{site}.mlp.in"), &x2, &hidden, None, &um, &all)?;
    let gelu = adv.trace.whole(&format!("{site}.mlp:gelu"))?;
    adv.put(&format!("{site}.mlp.gelu"), &hidden, gelu.clone())?;
    let zm = adv.trace.whole(&format!("{site}.mlp.out:linear"))?;
    adv.linear(&format!("{site}.mlp.out"), &gelu, &STREAM, None, &zm, &all)?;
    let sum = adv.trace.whole(&format!("{site}.mlp.residual:add"))?;
    let x3 = adv.trace.whole(&format!("{site}.norm3:layernorm"))?;
    adv.layernorm_on(&format!("{site}.norm3"), &sum, &x3, &tok, &[n, c])
}

/// The merged item attention outputs `(N, C, E)` from one `(H, N, D)` per column.
fn merged(y: &[IntTensor]) -> IntTensor {
    let parts: Vec<IntTensor> = y.iter().map(IntTensor::merge_heads).collect();
    IntTensor::stack(1, &parts)
}

/// Block `i` whole: the model's pass and the advice from it; the last block on the
/// target column when `target`.
fn block_advice(adv: &mut Advice, i: usize, x: &IntTensor, target: bool) -> Result<()> {
    let last = i + 1 == adv.params.arch.L;
    let x1 = feature_advice(adv, i, x, last && target)?;
    let (q, k, v) = qkv_advice(adv, i, &x1, last)?;
    let Some(q) = q else {
        return Ok(());
    };
    let (scores, e, y) = item_calls(adv, i)?;
    item_advice_heads(adv, i, (&q, &k, &v), (&scores, &e, &y))?;
    // The pairs of the model's trace are no longer read.
    drop((scores, e));
    post_advice(adv, i, &merged(&y))
}

/// The witness of a chunk of phase A under `graph`, from the run, the boundaries of
/// the cut and the committed cache, before the limbs and multiplicities, which
/// `gkr::complete` derives.
#[allow(clippy::too_many_arguments)]
pub fn chunk_witness(
    graph: &Graph,
    params: &Params,
    run: &Run,
    chunk: Chunk,
    boundaries: &BTreeMap<String, Tensor<F>>,
    cache: &Tensor<F>,
    policy: &CommitPolicy,
) -> Result<Witness> {
    let src = Source::Train {
        features: &run.train_features,
        targets: &run.train_targets,
    };
    net_witness(
        graph,
        params,
        Net::V2,
        &src,
        chunk,
        boundaries,
        cache,
        policy,
    )
}

/// The block `i` of phase A of a network, the compressor's last on every column.
fn block_pass(ops: &mut Ops, net: Net, i: usize, x: &IntTensor) -> Result<()> {
    if i + 1 == ops.params.arch.L && !net.keeps_target() {
        let site = format!("block{i}");
        let x1 = feature_block(ops, &site, x, false)?;
        ops.linear(&format!("{site}.item.k"), &x1)?;
        ops.linear(&format!("{site}.item.v"), &x1)?;
    } else {
        phase_a_block(ops, i, x)?;
    }
    Ok(())
}

/// The context from `com_Z` under `params_g` and the advice of its MLP: the
/// quotients and remainders of its two layers, its GELU and the clamp of its residual
/// sum.
fn mlp_advice(mlp: &Params, z: &IntTensor, policy: &CommitPolicy) -> Result<(IntTensor, Witness)> {
    let mut trace = Capture::default();
    let ctx = {
        let mut ops = Ops::new(mlp, &mut trace)?;
        crate::model::taco::mlp(&mut ops, z)?
    };
    let mut adv = Advice::new(mlp, policy, trace);
    let all: Vec<usize> = (0..z.shape[0] * z.shape[1]).collect();
    let hidden = ["row", "column", "hidden"];
    let um = adv.trace.whole(&format!("{MLP_IN}:linear"))?;
    adv.linear(MLP_IN, z, &hidden, None, &um, &all)?;
    let g = adv.trace.whole(&format!("{MLP_SITE}:gelu"))?;
    adv.put(&format!("{MLP_SITE}.gelu"), &hidden, g.clone())?;
    let om = adv.trace.whole(&format!("{MLP_OUT}:linear"))?;
    let o = adv.linear(MLP_OUT, &g, &STREAM, None, &om, &all)?;
    let sum = IntTensor::new(
        z.shape.clone(),
        z.data.iter().zip(&o.data).map(|(a, b)| a + b).collect(),
    );
    let key = format!("{MLP_RESIDUAL}:add");
    let bits = *mlp
        .clamp_bits
        .get(&key)
        .ok_or_else(|| TabpfnError::Witness(format!("no clamp width for {key}")))?;
    if adv.saturate(MLP_RESIDUAL, &STREAM, &sum, bits)? != ctx {
        return Err(differs("the context"));
    }
    Ok((ctx, adv.witness()?))
}

/// The witness of a chunk of phase A of the network `net` from its source, under
/// `graph`, from the boundaries of the cut and the committed cache, before the limbs
/// and multiplicities.
#[allow(clippy::too_many_arguments)]
pub fn net_witness(
    graph: &Graph,
    params: &Params,
    net: Net,
    src: &Source,
    chunk: Chunk,
    boundaries: &BTreeMap<String, Tensor<F>>,
    cache: &Tensor<F>,
    policy: &CommitPolicy,
) -> Result<Witness> {
    let a = params.arch.clone();
    let dims = src.dims();
    let train = |i: usize| format!("block{i}.item.train");
    let first = matches!(chunk, Chunk::All | Chunk::Block(0) | Chunk::Pre(0));
    // The predictor's context, and the advice of its MLP, in the chunk of block 0.
    let (context, mlp_witness) = match (net, src) {
        (Net::Predictor, Source::Context { z, mlp }) if first => {
            let (ctx, w) = mlp_advice(mlp, z, policy)?;
            (Some(ctx), Some(w))
        }
        (Net::Predictor, Source::Context { .. }) | (_, Source::Train { .. }) => (None, None),
        _ => {
            return Err(TabpfnError::Statement(format!(
                "the {} network from another source",
                net.name()
            )));
        }
    };
    if matches!(chunk, Chunk::Rows(_)) {
        return Err(TabpfnError::Statement(
            "the test rows have a witness of their own".into(),
        ));
    }
    // The model on the chunk alone, keeping what its advice reads.
    let mut trace = match chunk {
        Chunk::Pre(i) => {
            let it = train(i);
            Capture::keeping(Box::new(move |key, _| !key.starts_with(&it)))
        }
        _ => Capture::default(),
    };
    let stream = |i: usize| boundary(boundaries, &stream_name(i));
    {
        let began = std::time::Instant::now();
        let mut ops = Ops::new(params, &mut trace)?;
        let start = |ops: &mut Ops, i: usize| -> Result<IntTensor> {
            match (i, src, &context) {
                (0, Source::Train { features, targets }, _) => Ok(embed(ops, features, targets)?),
                (0, _, Some(ctx)) => Ok(ctx.clone()),
                (0, _, None) => Err(TabpfnError::Witness("no context".into())),
                _ => stream(i),
            }
        };
        match chunk {
            Chunk::All => {
                let x = start(&mut ops, 0)?;
                let mut x = Some(x);
                for i in 0..a.L {
                    let xi = x.take().expect("a stream before the last block");
                    if i + 1 == a.L {
                        block_pass(&mut ops, net, i, &xi)?;
                    } else {
                        x = phase_a_block(&mut ops, i, &xi)?.0;
                    }
                }
            }
            Chunk::Block(i) => {
                let x = start(&mut ops, i)?;
                block_pass(&mut ops, net, i, &x)?;
            }
            Chunk::Pre(i) => {
                let x = start(&mut ops, i)?;
                let site = format!("block{i}");
                let x1 = feature_block(&mut ops, &site, &x, false)?;
                for part in ["k", "v", "q"] {
                    ops.linear(&format!("{site}.item.{part}"), &x1)?;
                }
            }
            Chunk::Column(i, c) => {
                let part = |p: &str| boundary(boundaries, &format!("block{i}.item.{p}.c{c}"));
                let (q, k, v) = (part("q")?, part("k")?, part("v")?);
                let y = attend_column(&mut ops, &train(i), &q, &k, &v)?;
                if y != part("y")?.merge_heads() {
                    return Err(differs(&format!("the attention output of column {c}")));
                }
            }
            Chunk::Post(i) => {
                let site = format!("block{i}");
                let x1 = boundary(boundaries, &format!("{site}.x1"))?;
                let ys: Vec<IntTensor> = (0..dims.columns())
                    .map(|c| boundary(boundaries, &format!("{site}.item.y.c{c}")))
                    .collect::<Result<_>>()?;
                let attn = ops.linear(&format!("{site}.item.out"), &merged(&ys))?;
                item_residual_and_mlp(&mut ops, &site, &x1, &attn)?;
            }
            Chunk::Rows(_) => unreachable!("refused above"),
        }
        ops.times.add("total", began);
        ops.times.print("advice-model");
    }
    crate::profile::stage("advice: the model on the chunk");
    let mut adv = Advice::new(params, policy, trace);
    if first && let Source::Train { features, targets } = src {
        embed_advice(&mut adv, features, targets)?;
    }
    let x_in = |adv: &Advice, i: usize| -> Result<IntTensor> {
        if i == 0
            && let Some(ctx) = &context
        {
            Ok(ctx.clone())
        } else if i == 0 {
            // The stream the model built from the embedding.
            let xf = adv.trace.whole("embed.column:add")?;
            let xt = adv.trace.whole("embed.target:linear")?;
            let (n, e) = (xt.shape[0], xt.shape[1]);
            Ok(IntTensor::concat(1, &[&xf, &xt.reshape(vec![n, 1, e])]))
        } else {
            stream(i)
        }
    };
    match chunk {
        Chunk::All => {
            let mut x = x_in(&adv, 0)?;
            for i in 0..a.L {
                block_advice(&mut adv, i, &x, net.keeps_target())?;
                if i + 1 < a.L {
                    x = adv.trace.whole(&format!("block{i}.norm3:layernorm"))?;
                }
            }
        }
        Chunk::Block(i) => {
            let x = x_in(&adv, i)?;
            block_advice(&mut adv, i, &x, net.keeps_target())?;
        }
        Chunk::Pre(i) => {
            let x = x_in(&adv, i)?;
            let x1 = feature_advice(&mut adv, i, &x, false)?;
            qkv_advice(&mut adv, i, &x1, false)?;
        }
        Chunk::Column(i, c) => {
            let part = |p: &str| boundary(boundaries, &format!("block{i}.item.{p}.c{c}"));
            let (q, k, v) = (part("q")?, part("k")?, part("v")?);
            let it = train(i);
            let (s, e, y) = (
                adv.trace.whole(&format!("{it}:scores"))?,
                adv.trace.whole(&format!("{it}:softmax"))?,
                adv.trace.whole(&format!("{it}:attend"))?,
            );
            item_advice_column(&mut adv, i, c, (&q, &k, &v), (&s, &e, &y))?;
        }
        Chunk::Post(i) => {
            let site = format!("block{i}");
            let ys: Vec<IntTensor> = (0..dims.columns())
                .map(|c| boundary(boundaries, &format!("{site}.item.y.c{c}")))
                .collect::<Result<_>>()?;
            post_advice(&mut adv, i, &merged(&ys))?;
        }
        Chunk::Rows(_) => unreachable!("refused above"),
    }

    crate::profile::stage("advice: derived from the trace");
    let mut w = adv.witness()?;
    drop(adv);
    if let Some(mw) = mlp_witness {
        w.values.extend(mw.values);
    }
    crate::profile::stage("advice: as tensors");
    let mut setup = param_tensors(params)?;
    match src {
        Source::Train { features, targets } => setup.extend(inputs_of(features, targets)?),
        Source::Context { z, mlp } => {
            setup.insert(Z.into(), z_tensor(z)?);
            setup.extend(
                param_tensors(mlp)?
                    .into_iter()
                    .filter(|(n, _)| n.starts_with(&format!("{MLP_SITE}."))),
            );
        }
    }
    setup.insert("in.columns".into(), column_selection(params, dims)?);
    setup.insert("cache".into(), cache.clone());
    for n in &graph.nodes {
        if let Some(t) = boundaries.get(&n.name) {
            setup.insert(n.name.clone(), t.clone());
        }
    }
    fill_committed(graph, &mut w, setup)?;
    crate::profile::stage("advice: the inputs and parameters");
    Ok(w)
}

/// The advice of the item attention of the test rows `x1`, `(K, C, E)`, of block `i`
/// against the head-0 keys and values `(N, C, D)` of the cache: the queries, then one
/// attention per head batched over the columns, which the heads share the keys and
/// values of. Returns the merged outputs `(K, C, E)`.
fn test_item_advice(
    adv: &mut Advice,
    i: usize,
    x1: &IntTensor,
    keys: &IntTensor,
    values: &IntTensor,
) -> Result<IntTensor> {
    let a = adv.params.arch.clone();
    let site = format!("block{i}.item.test");
    let (k, c) = (x1.shape[0], x1.shape[1]);
    let all: Vec<usize> = (0..k * c).collect();
    let qm = adv.trace.whole(&format!("block{i}.item.q:linear"))?;
    let q = adv.linear(&format!("block{i}.item.q"), x1, &STREAM, None, &qm, &all)?;
    let scores = adv.trace.take(&format!("{site}:scores"))?;
    let e = adv.trace.take(&format!("{site}:softmax"))?;
    let y = adv.trace.take(&format!("{site}:attend"))?;
    if scores.len() != c || e.len() != c || y.len() != c {
        return Err(differs(&format!("{site}: the number of columns")));
    }
    let column = |t: &IntTensor, col: usize| t.select(1, col);
    for (col, s) in scores.iter().enumerate() {
        let kc = column(keys, col);
        let shared = IntTensor::stack(0, &vec![kc; a.H]);
        check_scores(&site, &column_heads(&q, col, a.H), &shared, s)?;
    }
    let vs: Vec<IntTensor> = (0..c).map(|col| column(values, col)).collect();
    // The scores, exponentials and outputs of each head, gathered in parallel as in
    // `item_advice_heads`.
    type Head = (IntTensor, IntTensor, IntTensor);
    let heads: Vec<Head> = (0..a.H)
        .into_par_iter()
        .map(|h| {
            let pick =
                |t: &[IntTensor]| -> Vec<IntTensor> { t.iter().map(|x| x.select(0, h)).collect() };
            (rows(&pick(&scores)), rows(&pick(&e)), rows(&pick(&y)))
        })
        .collect();
    for (h, (scores, e, y)) in heads.into_iter().enumerate() {
        adv.attention(
            &format!("{site}.h{h}"),
            &site,
            &scores,
            &e,
            &vs,
            &y,
            ["column", "row", "key"],
            [c, k],
        )?;
    }
    Ok(merged(&y))
}

/// The witness of the compressor's K test rows (`Chunk::Rows`) under `graph`: the
/// model's pass of the test rows `(features, targets)` against the shard's cache
/// `cache`, `(N, C, D)` per block, and the advice from it; the inputs are the shard's
/// training rows of `com_X`, the statistics of `com_S`, the committed cache and
/// `com_Z`. The test rows of an honest prover are the shard's last K rows with the
/// target of its statistics, which the graph derives from `com_X` and `com_S`.
#[allow(clippy::too_many_arguments)]
pub fn rows_witness(
    graph: &Graph,
    params: &Params,
    train: (&IntTensor, &IntTensor),
    test: (&IntTensor, &IntTensor),
    stats: &Tensor<F>,
    cache: (&Cache, &Tensor<F>),
    z: &Tensor<F>,
    policy: &CommitPolicy,
) -> Result<Witness> {
    let a = params.arch.clone();
    let mut trace = Capture::default();
    let out = {
        let began = std::time::Instant::now();
        let mut ops = Ops::new(params, &mut trace)?;
        let out = compressor_rows(&mut ops, cache.0, test.0, test.1)?;
        ops.times.add("total", began);
        ops.times.print("advice-model");
        out
    };
    crate::profile::stage("advice: the model on the chunk");
    let mut adv = Advice::new(params, policy, trace);
    embed_advice(&mut adv, test.0, test.1)?;
    let xf = adv.trace.whole("embed.column:add")?;
    let xt = adv.trace.whole("embed.target:linear")?;
    let (k, e) = (xt.shape[0], xt.shape[1]);
    let mut x = IntTensor::concat(1, &[&xf, &xt.reshape(vec![k, 1, e])]);
    for i in 0..a.L {
        let x1 = feature_advice(&mut adv, i, &x, false)?;
        let attn = test_item_advice(&mut adv, i, &x1, &cache.0.keys[i], &cache.0.values[i])?;
        post_advice(&mut adv, i, &attn)?;
        x = adv.trace.whole(&format!("block{i}.norm3:layernorm"))?;
    }
    if x != out {
        return Err(differs("the output of the test rows"));
    }
    crate::profile::stage("advice: derived from the trace");
    let mut w = adv.witness()?;
    drop(adv);
    crate::profile::stage("advice: as tensors");
    let dims = QueryDims {
        n: train.0.shape[0],
        g: train.0.shape[1],
    };
    let mut setup = param_tensors(params)?;
    setup.extend(inputs_of(train.0, train.1)?);
    setup.insert("stats".into(), stats.clone());
    setup.insert(TEST_TARGET.into(), test_target_tensor(params)?);
    setup.insert("in.columns".into(), column_selection(params, dims)?);
    setup.insert("cache".into(), cache.1.clone());
    setup.insert(Z.into(), z.clone());
    fill_committed(graph, &mut w, setup)?;
    crate::profile::stage("advice: the inputs and parameters");
    Ok(w)
}
