//! The forward pass of the integer TabPFN v2 on the primitives of `ops`: the
//! embedding, the attention between features and between items, the two phases of
//! `qtab.twophase` and the one-shot pass of `qtab.reference`. The site names and
//! the order of the operations are those of the Python, so that the trace of a
//! phase is comparable entry by entry.

use super::ops::{ModelError, Ops, Result};
use super::tensor::IntTensor;

/// What the test rows read from the training rows: per block, the head-0 keys and
/// values of the item attention, `(N, C, D)`, or `(N, 1, D)` in the last block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cache {
    pub keys: Vec<IntTensor>,
    pub values: Vec<IntTensor>,
}

impl Cache {
    /// Number of cached integers.
    pub fn size(&self) -> usize {
        self.keys
            .iter()
            .chain(&self.values)
            .map(IntTensor::len)
            .sum()
    }

    /// `2 · D · N · ((L − 1) · C + 1)`, the formula of `two_phase.md`.
    pub fn expected_size(n_train: usize, columns: usize, blocks: usize, head_dim: usize) -> usize {
        2 * head_dim * n_train * ((blocks - 1) * columns + 1)
    }
}

/// One token per feature group plus the target token: `(R, C, E)`.
pub fn embed(ops: &mut Ops, features: &IntTensor, targets: &IntTensor) -> Result<IntTensor> {
    if features.ndim() != 3 || targets.ndim() != 2 || features.shape[0] != targets.shape[0] {
        return Err(ModelError::Shape(format!(
            "inputs {:?} and {:?}",
            features.shape, targets.shape
        )));
    }
    let groups = features.shape[1];
    if groups > ops.params.arch.max_groups {
        return Err(ModelError::Shape(format!(
            "{groups} feature groups, at most {}",
            ops.params.arch.max_groups
        )));
    }
    let column = ops.params.column_embeddings.slice(0, 0, groups);
    let features = ops.input("input.features", features)?;
    let targets = ops.input("input.targets", targets)?;
    let column = ops.input("input.column_embeddings", &column)?;
    let x_features = ops.linear("embed.features", &features)?;
    let x_features = ops.add("embed.column", &x_features, &column)?;
    let x_target = ops.linear("embed.target", &targets)?;
    let rows = x_target.shape[0];
    let width = x_target.shape[1];
    let x_target = x_target.reshape(vec![rows, 1, width]);
    Ok(IntTensor::concat(1, &[&x_features, &x_target]))
}

/// Attention between the columns of each row, `x` being `(R, C, E)`. With
/// `target_only`, the target column is the only query and the result is `(R, 1, E)`.
fn feature_attention(
    ops: &mut Ops,
    site: &str,
    x: &IntTensor,
    target_only: bool,
) -> Result<IntTensor> {
    let heads = ops.params.arch.H;
    let queries = if target_only {
        x.slice(1, x.shape[1] - 1, x.shape[1])
    } else {
        x.clone()
    };
    let q = ops.linear(&format!("{site}.q"), &queries)?.heads(heads);
    let k = ops.linear(&format!("{site}.k"), x)?.heads(heads);
    let v = ops.linear(&format!("{site}.v"), x)?.heads(heads);
    let s = ops.scores(site, &q, &k)?;
    let p = ops.softmax(site, &s)?;
    let out = ops.attend(site, &p, &v)?.merge_heads();
    ops.linear(&format!("{site}.out"), &out)
}

/// The feature attention, its residual and the first LayerNorm of block `i`; the
/// last block keeps the target column only.
pub fn feature_block(ops: &mut Ops, site: &str, x: &IntTensor, last: bool) -> Result<IntTensor> {
    let attn = feature_attention(ops, &format!("{site}.feature"), x, last)?;
    let residual_in = if last {
        x.slice(1, x.shape[1] - 1, x.shape[1])
    } else {
        x.clone()
    };
    let sum = ops.add(&format!("{site}.feature.residual"), &residual_in, &attn)?;
    ops.layernorm(&format!("{site}.norm1"), &sum)
}

/// The item attention output `(R, C, H · D)` for one column, from `(H, R, D)` queries.
pub fn attend_column(
    ops: &mut Ops,
    site: &str,
    q: &IntTensor,
    k: &IntTensor,
    v: &IntTensor,
) -> Result<IntTensor> {
    let s = ops.scores(site, q, k)?;
    let p = ops.softmax(site, &s)?;
    Ok(ops.attend(site, &p, v)?.merge_heads())
}

/// The second residual and LayerNorm, the MLP, the third residual and LayerNorm.
pub fn item_residual_and_mlp(
    ops: &mut Ops,
    site: &str,
    x: &IntTensor,
    attn: &IntTensor,
) -> Result<IntTensor> {
    let sum = ops.add(&format!("{site}.item.residual"), x, attn)?;
    let x = ops.layernorm(&format!("{site}.norm2"), &sum)?;
    let hidden = ops.linear(&format!("{site}.mlp.in"), &x)?;
    let hidden = ops.gelu(&format!("{site}.mlp"), &hidden)?;
    let mlp = ops.linear(&format!("{site}.mlp.out"), &hidden)?;
    let sum = ops.add(&format!("{site}.mlp.residual"), &x, &mlp)?;
    ops.layernorm(&format!("{site}.norm3"), &sum)
}

/// Phase A: the training rows through the model, returning the cache. The last
/// block stops at its keys and values of the target column.
pub fn phase_a(ops: &mut Ops, features: &IntTensor, targets: &IntTensor) -> Result<Cache> {
    let blocks = ops.params.arch.L;
    let mut x = embed(ops, features, targets)?;
    let mut cache = Cache {
        keys: Vec::with_capacity(blocks),
        values: Vec::with_capacity(blocks),
    };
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

/// Block `i` of phase A on the stream `x` of the training rows, `(N, C, E)`: the
/// stream after the block, none in the last block, and the block's head-0 keys and
/// values, which the cache holds.
pub fn phase_a_block(
    ops: &mut Ops,
    i: usize,
    x: &IntTensor,
) -> Result<(Option<IntTensor>, IntTensor, IntTensor)> {
    let (heads, head_dim, blocks) = (ops.params.arch.H, ops.params.arch.D, ops.params.arch.L);
    let site = format!("block{i}");
    let last = i + 1 == blocks;
    let x = feature_block(ops, &site, x, last)?;
    let k_all = ops.linear(&format!("{site}.item.k"), &x)?;
    let v_all = ops.linear(&format!("{site}.item.v"), &x)?;
    let (keys, values) = (k_all.slice(2, 0, head_dim), v_all.slice(2, 0, head_dim));
    if last {
        return Ok((None, keys, values));
    }
    let q_all = ops.linear(&format!("{site}.item.q"), &x)?;
    let train_site = format!("{site}.item.train");
    let mut outputs = Vec::with_capacity(x.shape[1]);
    for c in 0..x.shape[1] {
        let (q, k, v) = (
            q_all.select(1, c).heads(heads),
            k_all.select(1, c).heads(heads),
            v_all.select(1, c).heads(heads),
        );
        outputs.push(attend_column(ops, &train_site, &q, &k, &v)?);
    }
    let attn = ops.linear(&format!("{site}.item.out"), &IntTensor::stack(1, &outputs))?;
    let x = item_residual_and_mlp(ops, &site, &x, &attn)?;
    Ok((Some(x), keys, values))
}

/// Phase B: the `(M, n_out)` logits of test rows from the cache alone.
pub fn phase_b(
    ops: &mut Ops,
    cache: &Cache,
    features: &IntTensor,
    targets: &IntTensor,
) -> Result<IntTensor> {
    let (heads, blocks) = (ops.params.arch.H, ops.params.arch.L);
    if cache.keys.len() != blocks || cache.values.len() != blocks {
        return Err(ModelError::Shape(format!(
            "cache of {} blocks, expected {blocks}",
            cache.keys.len()
        )));
    }
    let mut x = embed(ops, features, targets)?;
    for i in 0..blocks {
        let site = format!("block{i}");
        x = feature_block(ops, &site, &x, i + 1 == blocks)?;
        let q_all = ops.linear(&format!("{site}.item.q"), &x)?;
        let (keys, values) = (&cache.keys[i], &cache.values[i]);
        if keys.shape[1] != x.shape[1] || values.shape != keys.shape {
            return Err(ModelError::Shape(format!(
                "{site}: cache {:?} against {:?} tokens",
                keys.shape, x.shape
            )));
        }
        let test_site = format!("{site}.item.test");
        let mut outputs = Vec::with_capacity(x.shape[1]);
        for c in 0..x.shape[1] {
            let q = q_all.select(1, c).heads(heads);
            let k = keys
                .slice(1, c, c + 1)
                .reshape(vec![1, keys.shape[0], keys.shape[2]]);
            let v = values
                .slice(1, c, c + 1)
                .reshape(vec![1, keys.shape[0], keys.shape[2]]);
            outputs.push(attend_column(ops, &test_site, &q, &k, &v)?);
        }
        let attn = ops.linear(&format!("{site}.item.out"), &IntTensor::stack(1, &outputs))?;
        x = item_residual_and_mlp(ops, &site, &x, &attn)?;
    }
    head(ops, &x.select(1, x.shape[1] - 1))
}

/// The two linear layers and the GELU of the head on `(M, E)` target tokens.
fn head(ops: &mut Ops, tokens: &IntTensor) -> Result<IntTensor> {
    let hidden = ops.linear("head.in", tokens)?;
    let hidden = ops.gelu("head", &hidden)?;
    ops.linear("head.out", &hidden)
}

/// The one-shot pass of `qtab.reference.ReferenceModel.forward`: the training rows
/// followed by the test rows, every block in full, the test rows reading the head-0
/// keys and values with all their query heads. Returns the `(M, n_out)` logits.
pub fn forward(
    ops: &mut Ops,
    features: &IntTensor,
    targets: &IntTensor,
    n_train: usize,
) -> Result<IntTensor> {
    let (heads, blocks) = (ops.params.arch.H, ops.params.arch.L);
    let rows = features.shape[0];
    if n_train > rows {
        return Err(ModelError::Shape(format!(
            "{n_train} training rows of {rows}"
        )));
    }
    let mut x = embed(ops, features, targets)?;
    for i in 0..blocks {
        let site = format!("block{i}");
        x = feature_block(ops, &site, &x, false)?;
        let train = x.slice(0, 0, n_train);
        let q_all = ops.linear(&format!("{site}.item.q"), &x)?;
        let k_all = ops.linear(&format!("{site}.item.k"), &train)?;
        let v_all = ops.linear(&format!("{site}.item.v"), &train)?;
        let (train_site, test_site) = (format!("{site}.item.train"), format!("{site}.item.test"));
        let mut outputs = Vec::with_capacity(x.shape[1]);
        for c in 0..x.shape[1] {
            let q = q_all.select(1, c).heads(heads); // (H, R, D)
            let k = k_all.select(1, c).heads(heads); // (H, N, D)
            let v = v_all.select(1, c).heads(heads);
            let out_train = attend_column(ops, &train_site, &q.slice(1, 0, n_train), &k, &v)?;
            let out_test = attend_column(
                ops,
                &test_site,
                &q.slice(1, n_train, rows),
                &k.slice(0, 0, 1),
                &v.slice(0, 0, 1),
            )?;
            outputs.push(IntTensor::concat(0, &[&out_train, &out_test]));
        }
        let attn = ops.linear(&format!("{site}.item.out"), &IntTensor::stack(1, &outputs))?;
        x = item_residual_and_mlp(ops, &site, &x, &attn)?;
    }
    let test_tokens = x.slice(0, n_train, rows).select(1, x.shape[1] - 1);
    head(ops, &test_tokens)
}

/// The output softmax of the classifier wrapper on the first `n_classes` logits,
/// `(M, n_classes)` probabilities with `prob_frac_bits` fractional bits.
pub fn predict(ops: &mut Ops, logits: &IntTensor, n_classes: usize) -> Result<IntTensor> {
    if logits.ndim() != 2 || n_classes > logits.shape[1] {
        return Err(ModelError::Shape(format!(
            "{n_classes} classes of logits {:?}",
            logits.shape
        )));
    }
    ops.softmax("output", &logits.slice(1, 0, n_classes))
}
