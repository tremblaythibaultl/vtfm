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

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::advice::{Advice, Capture, Keep, differs, fill_committed};
use super::chunk::{Chunk, Cut, boundary_layouts, stream_name};
use super::query::QueryDims;
use super::setup::param_tensors;
use super::{Result, TabpfnError};
use crate::gkr::{CommitPolicy, Graph, Witness};
use crate::model::{
    Cache, IntTensor, Ops, Params, Run, attend_column, embed, feature_block, item_residual_and_mlp,
    phase_a,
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

/// Phase A over the training rows of a run, keeping the cache and the boundaries of
/// the cut. When the run carries a cache, the pass's must be it, bit for bit.
pub fn phase_a_pass(params: &Params, run: &Run, cut: Cut) -> Result<Pass> {
    let a = &params.arch;
    let keep: Keep = match cut {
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
    };
    let mut trace = Capture::keeping(keep);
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
    let dims = train_dims(run);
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
    Ok(Pass {
        cache,
        boundaries,
        exported,
    })
}

/// The inputs of `com_X`: the features `(row, group, feature)` and the targets
/// `(row, target)` of the training rows.
pub fn input_tensors(run: &Run) -> Result<BTreeMap<String, Tensor<F>>> {
    Ok([
        (
            "in.features".to_string(),
            Tensor::<F>::from_int(&["row", "group", "feature"], &run.train_features)?,
        ),
        (
            "in.targets".to_string(),
            Tensor::<F>::from_int(&["row", "target"], &run.train_targets)?,
        ),
    ]
    .into())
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
/// model's clamped scores `(B, S, K)`: equal when no clip.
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
fn embed_advice(adv: &mut Advice, run: &Run) -> Result<()> {
    let n = run.dims.N;
    let all: Vec<usize> = (0..n * run.dims.G).collect();
    let xf = adv.trace.whole("embed.features:linear")?;
    adv.linear(
        "embed.features",
        &run.train_features,
        &["row", "group", "lane"],
        None,
        &xf,
        &all,
    )?;
    let xt = adv.trace.whole("embed.target:linear")?;
    let all: Vec<usize> = (0..n).collect();
    adv.linear(
        "embed.target",
        &run.train_targets,
        &["row", "lane"],
        None,
        &xt,
        &all,
    )?;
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
    (scores, e, y): &Calls,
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
    // The scores, exponentials, values and outputs of each head, the heads gathered
    // in parallel: each is a copy of a sixth of the pairs.
    type Head = (IntTensor, IntTensor, Vec<IntTensor>, IntTensor);
    let heads: Vec<Head> = (0..a.H)
        .into_par_iter()
        .map(|h| {
            let pick =
                |t: &[IntTensor]| -> Vec<IntTensor> { t.iter().map(|x| x.select(0, h)).collect() };
            let values: Vec<IntTensor> = (0..c)
                .map(|col| column_heads(v, col, a.H).select(0, h))
                .collect();
            (rows(&pick(scores)), rows(&pick(e)), values, rows(&pick(y)))
        })
        .collect();
    for (h, (scores, e, values, y)) in heads.into_iter().enumerate() {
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
    adv.put(&format!("{site}.mlp.gelu"), &hidden, gelu.clone());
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

/// Block `i` whole: the model's pass and the advice from it.
fn block_advice(adv: &mut Advice, i: usize, x: &IntTensor) -> Result<()> {
    let last = i + 1 == adv.params.arch.L;
    let x1 = feature_advice(adv, i, x, last)?;
    let (q, k, v) = qkv_advice(adv, i, &x1, last)?;
    let Some(q) = q else {
        return Ok(());
    };
    let calls = item_calls(adv, i)?;
    item_advice_heads(adv, i, (&q, &k, &v), &calls)?;
    post_advice(adv, i, &merged(&calls.2))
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
    let a = params.arch.clone();
    let dims = train_dims(run);
    let train = |i: usize| format!("block{i}.item.train");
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
            if i == 0 {
                Ok(embed(ops, &run.train_features, &run.train_targets)?)
            } else {
                stream(i)
            }
        };
        match chunk {
            Chunk::All => {
                phase_a(&mut ops, &run.train_features, &run.train_targets)?;
            }
            Chunk::Block(i) => {
                let x = start(&mut ops, i)?;
                crate::model::phase_a_block(&mut ops, i, &x)?;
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
        }
        ops.times.add("total", began);
        ops.times.print("advice-model");
    }
    crate::profile::stage("advice: the model on the chunk");
    let mut adv = Advice::new(params, policy, trace);
    let embeds = matches!(chunk, Chunk::All | Chunk::Block(0) | Chunk::Pre(0));
    if embeds {
        embed_advice(&mut adv, run)?;
    }
    let x_in = |adv: &Advice, i: usize| -> Result<IntTensor> {
        if i == 0 {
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
                block_advice(&mut adv, i, &x)?;
                if i + 1 < a.L {
                    x = adv.trace.whole(&format!("block{i}.norm3:layernorm"))?;
                }
            }
        }
        Chunk::Block(i) => {
            let x = x_in(&adv, i)?;
            block_advice(&mut adv, i, &x)?;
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
    }

    crate::profile::stage("advice: derived from the trace");
    let mut w = adv.witness()?;
    drop(adv);
    crate::profile::stage("advice: as tensors");
    let mut setup = param_tensors(params)?;
    setup.extend(input_tensors(run)?);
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
