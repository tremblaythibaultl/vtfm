//! The witness of a query (plan, Section 7, M5): the inputs, the parameters, the
//! cache and the advice of one test row, from the model.
//!
//! Phase B of the row runs through `model::forward` with a sink which keeps every
//! traced tensor, i.e. the output of every primitive of `model::ops` under its site.
//! The advice which the model outputs is read from there: the quotients of the
//! linear layers, the exponentials, the attention outputs, the GELU outputs and the
//! LayerNorm outputs. The advice which the model computes and drops is computed
//! beside it in integers and checked against what it outputs: each remainder from the
//! accumulator against the quotient, the maxima, exponential remainders and selects
//! from the scores against the exponentials, each division remainder against
//! `[0, S)`, and the LayerNorm witnesses from `model::layernorm_stats`, the model's
//! own routine, against its output. The sites which the proven function leaves
//! without a clamp, the scores, the sums and the LayerNorm outputs, are of a width no
//! value reaches (`model::widths`), so that the model and the proven function agree
//! on every accepted input, and a disagreement here is an error of this crate.
//! Nothing is computed in floating point.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::query::QueryDims;
use super::setup::{CLIP_BITS, S_MAX, VARIANCE_BITS, cache_tensor, param_tensors};
use super::{Query, Result, TabpfnError, public_inputs};
use crate::gkr::{CommitPolicy, Graph, Kind, Witness};
use crate::model::export::Layer;
use crate::model::ops::floor_div;
use crate::model::trace::{TraceResult, TraceSink};
use crate::model::{Cache, IntTensor, Ops, Params, Run, layernorm_stats, phase_b};
use crate::poly::{F, Tensor, Values};

/// Which traced tensors a capture keeps: by key and by the index of the call
/// under that key.
pub(super) type Keep = Box<dyn Fn(&str, usize) -> bool>;

/// Keeps the traced tensors, by key, in call order: every one, or those `keep`
/// selects, so that a pass over the training rows keeps only what a chunk reads.
#[derive(Default)]
pub(super) struct Capture {
    seen: BTreeMap<String, Vec<IntTensor>>,
    calls: BTreeMap<String, usize>,
    keep: Option<Keep>,
}

impl TraceSink for Capture {
    fn record(&mut self, key: &str, tensor: &IntTensor) -> TraceResult<()> {
        let call = self.calls.entry(key.to_string()).or_default();
        let index = *call;
        *call += 1;
        if self.keep.as_ref().is_none_or(|k| k(key, index)) {
            // A large tensor is copied by every thread.
            let kept = if tensor.len() < 1 << 20 {
                tensor.clone()
            } else {
                IntTensor::new(
                    tensor.shape.clone(),
                    tensor.data.par_iter().copied().collect(),
                )
            };
            self.seen.entry(key.to_string()).or_default().push(kept);
        }
        Ok(())
    }
}

impl Capture {
    pub fn keeping(keep: Keep) -> Self {
        Self {
            keep: Some(keep),
            ..Self::default()
        }
    }

    /// The single traced tensor of a key, as traced.
    pub fn whole(&self, key: &str) -> Result<IntTensor> {
        let all = self.all(key)?;
        if all.len() != 1 {
            return Err(TabpfnError::Witness(format!(
                "{key}: {} tensors traced",
                all.len()
            )));
        }
        Ok(all[0].clone())
    }

    /// The traced tensors of a key, in call order, which the capture gives up.
    pub fn take(&mut self, key: &str) -> Result<Vec<IntTensor>> {
        self.seen
            .remove(key)
            .ok_or_else(|| TabpfnError::Witness(format!("the model traced no {key}")))
    }

    pub fn all(&self, key: &str) -> Result<&[IntTensor]> {
        self.seen
            .get(key)
            .map(Vec::as_slice)
            .ok_or_else(|| TabpfnError::Witness(format!("the model traced no {key}")))
    }

    /// The single traced tensor of a key, without its leading row axis of size 1.
    fn one(&self, key: &str) -> Result<IntTensor> {
        let all = self.all(key)?;
        if all.len() != 1 || all[0].shape[0] != 1 {
            return Err(TabpfnError::Witness(format!(
                "{key}: {} tensors of shape {:?}",
                all.len(),
                all[0].shape
            )));
        }
        Ok(all[0].clone().reshape(all[0].shape[1..].to_vec()))
    }
}

pub(super) fn differs(what: &str) -> TabpfnError {
    TabpfnError::Witness(format!("{what} differs from the model"))
}

/// `acc = x · Wᵀ + B` on the rows of `x` whose `bias_rows` entry is set, the bias
/// added there only, and its quotient and remainder by `2^shift`.
fn rescale(
    site: &str,
    x: &IntTensor,
    layer: &Layer,
    bias_rows: Option<&[bool]>,
) -> Result<(IntTensor, IntTensor)> {
    let (n_out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
    if x.last_dim() != n_in {
        return Err(TabpfnError::Witness(format!("{site}: input {:?}", x.shape)));
    }
    let rows = x.len() / n_in;
    let mut q = vec![0i64; rows * n_out];
    let mut r = vec![0i64; rows * n_out];
    q.par_chunks_mut(n_out)
        .zip(r.par_chunks_mut(n_out))
        .enumerate()
        .try_for_each(|(row, (q, r))| {
            let biased = bias_rows.is_none_or(|b| b[row]);
            for o in 0..n_out {
                let mut acc: i64 = 0;
                for i in 0..n_in {
                    acc = x.data[row * n_in + i]
                        .checked_mul(layer.weight.data[o * n_in + i])
                        .and_then(|p| acc.checked_add(p))
                        .ok_or_else(|| TabpfnError::Witness(format!("{site}: overflow")))?;
                }
                if biased && let Some(b) = &layer.bias {
                    acc = acc
                        .checked_add(b.data[o])
                        .ok_or_else(|| TabpfnError::Witness(format!("{site}: overflow")))?;
                }
                let quotient = acc >> layer.shift;
                q[o] = quotient;
                r[o] = acc - (quotient << layer.shift);
            }
            Ok::<(), TabpfnError>(())
        })?;
    let mut shape = x.shape.clone();
    *shape.last_mut().unwrap() = n_out;
    Ok((IntTensor::new(shape.clone(), q), IntTensor::new(shape, r)))
}

pub(super) struct Advice<'a> {
    pub params: &'a Params,
    pub policy: &'a CommitPolicy,
    pub trace: Capture,
    /// The advice under the graph's layouts, narrow (`poly::Values`) from the moment
    /// it is put, so that the integers it is made from are dropped as it is made.
    pub out: BTreeMap<String, Values>,
    /// Advice already under its layout, e.g. that of the preprocessing.
    pub fields: BTreeMap<String, Values>,
}

impl<'a> Advice<'a> {
    pub fn new(params: &'a Params, policy: &'a CommitPolicy, trace: Capture) -> Self {
        Self {
            params,
            policy,
            trace,
            out: BTreeMap::new(),
            fields: BTreeMap::new(),
        }
    }

    fn put_field(&mut self, name: &str, t: Values) {
        self.fields.insert(name.to_string(), t);
    }

    pub fn put(&mut self, name: &str, axes: &[&'static str], t: IntTensor) -> Result<()> {
        self.put_data(name, axes, &t.shape, &t.data)
    }

    /// The integers `data` of the C-order shape `shape` under the named axes.
    pub fn put_data(
        &mut self,
        name: &str,
        axes: &[&'static str],
        shape: &[usize],
        data: &[i64],
    ) -> Result<()> {
        let values = Values::from_int_shaped(axes, shape, data)?;
        self.out.insert(name.to_string(), values);
        Ok(())
    }

    /// The advice under the graph's layouts, moved out.
    pub fn witness(&mut self) -> Result<Witness> {
        Ok(Witness {
            values: std::mem::take(&mut self.out),
        })
    }

    /// The high part and the selectors of the proven clamp of `name`
    /// (`Arith::saturate`) on the unclamped `x`, to `bits` bits. Returns the clamped
    /// values, or a witness error when a value is beyond the reach of the clamp.
    pub(super) fn saturate(
        &mut self,
        name: &str,
        axes: &[&'static str],
        x: &IntTensor,
        bits: u32,
    ) -> Result<IntTensor> {
        let (top, bottom) = ((1i64 << (bits - 1)) - 1, -(1i64 << (bits - 1)));
        let reach = 1i64 << (CLIP_BITS - 1);
        let u: Vec<i64> = x.data.iter().map(|&v| v >> (bits - 1)).collect();
        if let Some(i) = u.iter().position(|w| !(-reach..reach).contains(w)) {
            return Err(TabpfnError::Witness(format!(
                "{name}: {} is beyond the reach of its clamp of {bits} bits",
                x.data[i]
            )));
        }
        let hi: Vec<i64> = u.iter().map(|&w| i64::from(w >= 1)).collect();
        let lo: Vec<i64> = u.iter().map(|&w| i64::from(w <= -2)).collect();
        let y: Vec<i64> = x.data.iter().map(|&v| v.clamp(bottom, top)).collect();
        for (part, t) in [("u", u), ("hi", hi), ("lo", lo)] {
            self.put(
                &format!("{name}.clip.{part}"),
                axes,
                IntTensor::new(x.shape.clone(), t),
            )?;
        }
        Ok(IntTensor::new(x.shape.clone(), y))
    }

    /// The remainder of a linear layer, its quotient when the policy commits
    /// quotients and the selectors of its clamp, the clamped quotient checked against
    /// the model's output on the rows `model_rows` of the result. Returns the clamped
    /// quotient.
    pub fn linear(
        &mut self,
        site: &str,
        x: &IntTensor,
        axes: &[&'static str],
        bias_rows: Option<&[bool]>,
        model: &IntTensor,
        model_rows: &[usize],
    ) -> Result<IntTensor> {
        let layer = &self.params.layers[site];
        let (q, r) = rescale(site, x, layer, bias_rows)?;
        let n_out = layer.weight.shape[0];
        let y = self.saturate(site, axes, &q, layer.clamp_bits)?;
        let model = model.clone().reshape(vec![model.len() / n_out, n_out]);
        for (k, &row) in model_rows.iter().enumerate() {
            if y.data[row * n_out..(row + 1) * n_out] != model.data[k * n_out..(k + 1) * n_out] {
                return Err(differs(&format!("{site}: the quotient of row {row}")));
            }
        }
        self.put(&format!("{site}.rem"), axes, r)?;
        if self.policy.quotients {
            self.put(site, axes, q)?;
        }
        Ok(y)
    }

    /// The softmax and division advice of one attention site on scores `(R, K)`
    /// rows by keys, exponentials of the same shape, values `(R / per_values, K, D)`
    /// for the rows of one value block, and outputs `(R, D)`, which are the clamp of
    /// the site `clamps` on the quotients of the division; written under the shapes
    /// of the graph.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        site: &str,
        clamps: &str,
        scores: &IntTensor,
        e: &IntTensor,
        values: &[IntTensor],
        y: &IntTensor,
        pair_axes: [&'static str; 3],
        row_shape: [usize; 2],
    ) -> Result<()> {
        let table = &self.params.exp_body;
        let size = (table.len() - 1) as i64;
        let shift = self.params.tables.exp_body.shift;
        let key = format!("{clamps}:attend");
        let clamp = *self
            .params
            .clamp_bits
            .get(&key)
            .ok_or_else(|| TabpfnError::Witness(format!("no clamp width for {key}")))?;
        let (top, bottom) = ((1i64 << (clamp - 1)) - 1, -(1i64 << (clamp - 1)));
        // Under a wide table of the exponential the site has no select, and every
        // index must be in the table.
        let score_key = format!("{clamps}:scores");
        let score_bits = *self
            .params
            .clamp_bits
            .get(&score_key)
            .ok_or_else(|| TabpfnError::Witness(format!("no clamp width for {score_key}")))?;
        let diff_bits = super::arith::difference_bits(score_bits);
        let wide = super::arith::wide_site(self.policy.wide_exp, diff_bits, shift, scores.len())
            .map(|bits| 1i64 << bits);
        let keys = scores.last_dim();
        let rows = scores.len() / keys;
        let d = y.last_dim();
        let per_block = rows / values.len();
        let mut max = vec![0i64; rows];
        let mut rho = vec![0i64; rows * keys];
        let mut quotient = vec![0i64; rows * d];
        let mut div_rem = vec![0i64; rows * d];
        max.par_iter_mut()
            .zip(rho.par_chunks_mut(keys))
            .zip(quotient.par_chunks_mut(d).zip(div_rem.par_chunks_mut(d)))
            .enumerate()
            .try_for_each(|(row, ((max, rho), (quotient, div_rem)))| {
                let s = &scores.data[row * keys..(row + 1) * keys];
                let ex = &e.data[row * keys..(row + 1) * keys];
                let m = *s.iter().max().unwrap();
                *max = m;
                for j in 0..keys {
                    let diff = m - s[j];
                    rho[j] = diff & ((1 << shift) - 1);
                    let h = diff >> shift;
                    if wide.is_some_and(|rows| h >= rows) {
                        return Err(TabpfnError::Witness(format!(
                            "{site}: the index {h} of pair ({row}, {j}) beyond the wide table"
                        )));
                    }
                    if ex[j] != table[h.min(size) as usize] {
                        return Err(differs(&format!("{site}: the exponential ({row}, {j})")));
                    }
                }
                let sum: i64 = ex.iter().sum();
                let v = &values[row / per_block];
                let mut o = vec![0i64; d];
                for (&x, vj) in ex.iter().zip(v.data.chunks(d)) {
                    for (ol, &w) in o.iter_mut().zip(vj) {
                        *ol += x * w;
                    }
                }
                for l in 0..d {
                    let q = floor_div(o[l], sum);
                    if q.clamp(bottom, top) != y.data[row * d + l] {
                        return Err(differs(&format!("{site}: the division ({row}, {l})")));
                    }
                    quotient[l] = q;
                    div_rem[l] = o[l] - q * sum;
                }
                Ok(())
            })?;
        let rows_axes = [pair_axes[0], pair_axes[1]];
        let pair_shape = vec![row_shape[0], row_shape[1], keys];
        let out_axes = [pair_axes[0], pair_axes[1], "dim"];
        let out_shape = vec![row_shape[0], row_shape[1], d];
        self.put_data(&format!("{site}.max"), &rows_axes, &row_shape, &max)?;
        self.put_data(&format!("{site}.exp.rem"), &pair_axes, &pair_shape, &rho)?;
        drop(rho);
        // The select of the pairs beyond the table, made only without a wide table.
        if wide.is_none() {
            let mut sigma = vec![0i64; rows * keys];
            sigma
                .par_chunks_mut(keys)
                .zip(max.par_iter())
                .enumerate()
                .for_each(|(row, (sigma, &m))| {
                    let s = &scores.data[row * keys..(row + 1) * keys];
                    for (o, &x) in sigma.iter_mut().zip(s) {
                        *o = i64::from((m - x) >> shift >= size);
                    }
                });
            self.put_data(&format!("{site}.beyond"), &pair_axes, &pair_shape, &sigma)?;
        }
        self.put_data(&format!("{site}.e"), &pair_axes, &pair_shape, &e.data)?;
        let quotient = IntTensor::new(out_shape.clone(), quotient);
        self.saturate(&format!("{site}.y"), &out_axes, &quotient, clamp)?;
        self.put(&format!("{site}.y"), &out_axes, quotient)?;
        self.put(
            &format!("{site}.div.rem"),
            &out_axes,
            IntTensor::new(out_shape, div_rem),
        )?;
        Ok(())
    }

    /// The LayerNorm witnesses of `site` on its input `x` of `(columns, E)`, checked
    /// against the model's output.
    fn layernorm(&mut self, site: &str, x: &IntTensor, model: &IntTensor) -> Result<()> {
        let tokens = x.len() / self.params.layernorm.width;
        self.layernorm_on(site, x, model, &["column"], &[tokens])
    }

    /// The LayerNorm witnesses of `site` on its input `x`, whose tokens are of the
    /// axes `tok` and the shape `shape`, checked against the model's output.
    pub fn layernorm_on(
        &mut self,
        site: &str,
        x: &IntTensor,
        model: &IntTensor,
        tok: &[&'static str],
        shape: &[usize],
    ) -> Result<()> {
        let ln = &self.params.layernorm;
        let (width, eps) = (ln.width, ln.eps_int);
        let (k, t) = (ln.mantissa_bits as i32, ln.rsqrt_bits as i32);
        let frac = self.params.formats.stream_frac_bits as i32;
        let out_shift = t + S_MAX / 2 - frac;
        let tokens = x.len() / width;
        let mut cols: BTreeMap<&'static str, Vec<i64>> = BTreeMap::new();
        let mut out = vec![0i64; tokens * width];
        let mut rem = vec![0i64; tokens * width];
        for tkn in 0..tokens {
            let row = &x.data[tkn * width..(tkn + 1) * width];
            let st = layernorm_stats(site, row, eps, k, t);
            let s = st.exponent;
            if s > S_MAX || st.variance >= 1 << VARIANCE_BITS {
                return Err(TabpfnError::Witness(format!(
                    "{site}: a variance of {} beyond the {VARIANCE_BITS} bits of the arithmetisation",
                    st.variance
                )));
            }
            let (a, c) = ((-s).max(0), s.max(0));
            let w = width as i64;
            for (name, v) in [
                ("mean", st.mean),
                ("mean.rem", st.total - st.mean * w),
                ("var", st.variance),
                ("var.rem", st.square_sum - (st.variance - eps) * w),
                ("exp", s as i64),
                ("pow.a", 1i64 << a),
                ("pow.c", 1i64 << c),
                ("pow.f", 1i64 << ((S_MAX - s) / 2)),
                ("mantissa", st.mantissa),
                ("mantissa.rem", (st.variance << a) - (st.mantissa << c)),
                ("rsqrt", st.rsqrt),
            ] {
                cols.entry(name).or_default().push(v);
            }
            debug_assert_eq!(floor_div(st.total, w), st.mean);
            for l in 0..width {
                let product = (row[l] - st.mean) * st.rsqrt * (1i64 << ((S_MAX - s) / 2));
                let y = product >> out_shift;
                if y != model.data[tkn * width + l] {
                    return Err(differs(&format!("{site}: the output of token {tkn}")));
                }
                out[tkn * width + l] = y;
                rem[tkn * width + l] = product - (y << out_shift);
            }
        }
        if shape.iter().product::<usize>() != tokens {
            return Err(TabpfnError::Witness(format!(
                "{site}: {tokens} tokens of shape {shape:?}"
            )));
        }
        for (name, v) in cols {
            self.put(
                &format!("{site}.{name}"),
                tok,
                IntTensor::new(shape.to_vec(), v),
            )?;
        }
        let mut axes = tok.to_vec();
        axes.push("lane");
        let mut full = shape.to_vec();
        full.push(width);
        self.put(
            &format!("{site}.rem"),
            &axes,
            IntTensor::new(full.clone(), rem),
        )?;
        if self.policy.quotients {
            self.put(site, &axes, IntTensor::new(full, out))?;
        }
        Ok(())
    }
}

/// The `(K, D)` slices of one block of the cache for its columns.
fn cache_columns(t: &IntTensor) -> Vec<IntTensor> {
    let (n, cols, d) = (t.shape[0], t.shape[1], t.shape[2]);
    (0..cols)
        .map(|c| t.slice(1, c, c + 1).reshape(vec![n, d]))
        .collect()
}

/// The witness of test row `row` of a run under `graph`, before the limbs and
/// multiplicities, which `gkr::complete` derives, and the row's logits `(1, n_out)`.
pub fn row_witness(
    graph: &Graph,
    params: &Params,
    run: &Run,
    row: usize,
    policy: &CommitPolicy,
) -> Result<(Witness, IntTensor)> {
    let a = params.arch.clone();
    let dims = QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let c = dims.columns();
    if row >= run.dims.M {
        return Err(TabpfnError::Statement(format!(
            "row {row} of {} test rows",
            run.dims.M
        )));
    }
    let features = run.test_features.slice(0, row, row + 1);
    let targets = run.test_targets.slice(0, row, row + 1);
    let cache = Cache {
        keys: run.cache_keys.clone(),
        values: run.cache_values.clone(),
    };
    let mut trace = Capture::default();
    let logits = {
        let mut ops = Ops::new(params, &mut trace)?;
        phase_b(&mut ops, &cache, &features, &targets)?
    };
    if logits.data[..] != run.logits.data[row * a.n_out..(row + 1) * a.n_out] {
        return Err(differs("the logits of the row"));
    }
    let mut adv = Advice::new(params, policy, trace);

    // The public inputs, as the verifier builds them, and the model inputs, which
    // are among them unless the graph derives them from the raw row (M9).
    let raw = graph.id("in.raw").is_some();
    let model = public_inputs(params, &Query::of_run(params, run, row)?)?;
    let feat = model["in.features"].to_int()?;
    let tgt = model["in.targets"].to_int()?;
    let (inputs, stats) = if raw {
        let stats = super::prep::Stats::of_run(run)?;
        let query = Query::raw_of_run(params, run, row)?;
        let w = super::prep::query_advice(
            params,
            &stats,
            query.raw.as_ref().expect("a raw query"),
            &run.test_features.select(0, row),
        )?;
        for (name, t) in w.values {
            adv.put_field(&name, t);
        }
        (public_inputs(params, &query)?, Some(stats))
    } else {
        (model, None)
    };

    // The embedding.
    let xf_model = adv.trace.one("embed.features:linear")?;
    let rows_g: Vec<usize> = (0..dims.g).collect();
    adv.linear(
        "embed.features",
        &feat,
        &["column", "lane"],
        None,
        &xf_model,
        &rows_g,
    )?;
    let xt_model = adv.trace.one("embed.target:linear")?;
    let bias_rows: Vec<bool> = (0..c).map(|k| k + 1 == c).collect();
    adv.linear(
        "embed.target",
        &tgt,
        &["column", "lane"],
        Some(&bias_rows),
        &xt_model,
        &[c - 1],
    )?;
    let mut x = {
        let xf = adv.trace.one("embed.column:add")?;
        let xt = xt_model.reshape(vec![1, a.E]);
        IntTensor::concat(0, &[&xf, &xt])
    };

    for i in 0..a.L {
        let last = i + 1 == a.L;
        let site = format!("block{i}");
        let fs = format!("{site}.feature");
        // The feature attention.
        let x_q = if last {
            x.slice(0, c - 1, c)
        } else {
            x.clone()
        };
        let queries = x_q.shape[0];
        let all: Vec<usize> = (0..queries).collect();
        let cols: Vec<usize> = (0..c).collect();
        let q_model = adv.trace.one(&format!("{fs}.q:linear"))?;
        let q = adv.linear(
            &format!("{fs}.q"),
            &x_q,
            &["column", "lane"],
            None,
            &q_model,
            &all,
        )?;
        let k_model = adv.trace.one(&format!("{fs}.k:linear"))?;
        let k = adv.linear(
            &format!("{fs}.k"),
            &x,
            &["kcol", "lane"],
            None,
            &k_model,
            &cols,
        )?;
        let v_model = adv.trace.one(&format!("{fs}.v:linear"))?;
        let v = adv.linear(
            &format!("{fs}.v"),
            &x,
            &["kcol", "lane"],
            None,
            &v_model,
            &cols,
        )?;
        let (qh, kh, vh) = (q.heads(a.H), k.heads(a.H), v.heads(a.H));
        let scores = adv.trace.one(&format!("{fs}:scores"))?;
        // The scores are the raw products: the model clamps them to the worst case of
        // the queries and keys, which no product reaches (`model::widths`).
        for h in 0..a.H {
            for qi in 0..queries {
                for kj in 0..c {
                    let s: i64 = (0..a.D)
                        .map(|dd| qh.get(&[h, qi, dd]) * kh.get(&[h, kj, dd]))
                        .sum();
                    if s != scores.get(&[h, qi, kj]) {
                        return Err(differs(&format!("{fs}: the score ({h}, {qi}, {kj})")));
                    }
                }
            }
        }
        let e = adv.trace.one(&format!("{fs}:softmax"))?;
        let y = adv.trace.one(&format!("{fs}:attend"))?;
        let values: Vec<IntTensor> = (0..a.H).map(|h| vh.select(0, h)).collect();
        adv.attention(
            &fs,
            &fs,
            &scores.clone().reshape(vec![a.H * queries, c]),
            &e.clone().reshape(vec![a.H * queries, c]),
            &values,
            &y.clone().reshape(vec![a.H * queries, a.D]),
            ["head", "column", "kcol"],
            [a.H, queries],
        )?;
        let merged = y.merge_heads();
        let out_model = adv.trace.one(&format!("{fs}.out:linear"))?;
        adv.linear(
            &format!("{fs}.out"),
            &merged,
            &["column", "lane"],
            None,
            &out_model,
            &all,
        )?;
        let sum = adv.trace.one(&format!("{fs}.residual:add"))?;
        let x1 = adv.trace.one(&format!("{site}.norm1:layernorm"))?;
        adv.layernorm(&format!("{site}.norm1"), &sum, &x1)?;

        // The item attention against the cache.
        let it = format!("{site}.item.test");
        let qi_model = adv.trace.one(&format!("{site}.item.q:linear"))?;
        let q = adv.linear(
            &format!("{site}.item.q"),
            &x1,
            &["column", "lane"],
            None,
            &qi_model,
            &all,
        )?;
        let key_blocks = cache_columns(&run.cache_keys[i]);
        let value_blocks = cache_columns(&run.cache_values[i]);
        let (scores_c, e_c, y_c) = (
            adv.trace.all(&format!("{it}:scores"))?.to_vec(),
            adv.trace.all(&format!("{it}:softmax"))?.to_vec(),
            adv.trace.all(&format!("{it}:attend"))?.to_vec(),
        );
        if scores_c.len() != queries {
            return Err(differs(&format!("{it}: the number of columns")));
        }
        let n = run.dims.N;
        let qh = q.heads(a.H); // (H, columns, D)
        for col in 0..queries {
            let kb = &key_blocks[col];
            for h in 0..a.H {
                for j in 0..n {
                    let s: i64 = (0..a.D)
                        .map(|dd| qh.get(&[h, col, dd]) * kb.get(&[j, dd]))
                        .sum();
                    if s != scores_c[col].get(&[h, 0, j]) {
                        return Err(differs(&format!("{it}: the score ({col}, {h}, {j})")));
                    }
                }
            }
        }
        let stack = |parts: &[IntTensor], last: usize| -> IntTensor {
            let refs: Vec<&IntTensor> = parts.iter().collect();
            IntTensor::concat(0, &refs).reshape(vec![queries * a.H, last])
        };
        adv.attention(
            &it,
            &it,
            &stack(&scores_c, n),
            &stack(&e_c, n),
            &value_blocks,
            &stack(&y_c, a.D),
            ["column", "head", "key"],
            [queries, a.H],
        )?;
        let merged: Vec<IntTensor> = y_c.iter().map(IntTensor::merge_heads).collect();
        let refs: Vec<&IntTensor> = merged.iter().collect();
        let attn = IntTensor::concat(0, &refs);
        let out_model = adv.trace.one(&format!("{site}.item.out:linear"))?;
        adv.linear(
            &format!("{site}.item.out"),
            &attn,
            &["column", "lane"],
            None,
            &out_model,
            &all,
        )?;
        let sum = adv.trace.one(&format!("{site}.item.residual:add"))?;
        let x2 = adv.trace.one(&format!("{site}.norm2:layernorm"))?;
        adv.layernorm(&format!("{site}.norm2"), &sum, &x2)?;
        let u_model = adv.trace.one(&format!("{site}.mlp.in:linear"))?;
        adv.linear(
            &format!("{site}.mlp.in"),
            &x2,
            &["column", "hidden"],
            None,
            &u_model,
            &all,
        )?;
        let gelu = adv.trace.one(&format!("{site}.mlp:gelu"))?;
        adv.put(
            &format!("{site}.mlp.gelu"),
            &["column", "hidden"],
            gelu.clone(),
        )?;
        let z_model = adv.trace.one(&format!("{site}.mlp.out:linear"))?;
        adv.linear(
            &format!("{site}.mlp.out"),
            &gelu,
            &["column", "lane"],
            None,
            &z_model,
            &all,
        )?;
        let sum = adv.trace.one(&format!("{site}.mlp.residual:add"))?;
        x = adv.trace.one(&format!("{site}.norm3:layernorm"))?;
        adv.layernorm(&format!("{site}.norm3"), &sum, &x)?;
    }

    // The head on the target token.
    let u_model = adv.trace.one("head.in:linear")?;
    adv.linear("head.in", &x, &["column", "hidden"], None, &u_model, &[0])?;
    let gelu = adv.trace.one("head:gelu")?;
    let gelu = gelu.reshape(vec![1, a.X]);
    adv.put("head.gelu", &["column", "hidden"], gelu.clone())?;
    let logit_model = adv.trace.one("head.out:linear")?;
    adv.linear(
        "head.out",
        &gelu,
        &["column", "logit"],
        None,
        &logit_model,
        &[0],
    )?;

    // Every advice, input, parameter, the cache and the statistics, under the
    // graph's layouts.
    let mut w = adv.witness()?;
    for (name, t) in inputs {
        w.insert(&name, t);
    }
    let mut setup = param_tensors(params)?;
    setup.insert(
        "cache".to_string(),
        cache_tensor(&run.cache_keys, &run.cache_values, c)?,
    );
    if let Some(stats) = stats {
        setup.insert("stats".to_string(), stats.tensor()?);
    }
    for (name, t) in std::mem::take(&mut adv.fields) {
        w.insert(&name, t);
    }
    fill_committed(graph, &mut w, setup)?;
    Ok((w, logits))
}

/// The inputs and parameters of a graph which the witness lacks, from `setup` and
/// under the graph's layouts, which may name the axes otherwise.
pub(super) fn fill_committed(
    graph: &Graph,
    w: &mut Witness,
    mut setup: BTreeMap<String, Tensor<F>>,
) -> Result<()> {
    for n in &graph.nodes {
        if matches!(n.kind, Kind::Param | Kind::Input) && !w.values.contains_key(&n.name) {
            let t = setup
                .remove(&n.name)
                .ok_or_else(|| TabpfnError::Witness(format!("no value for {}", n.name)))?;
            if t.layout().padded_sizes() != n.layout.padded_sizes()
                || t.layout().real_sizes() != n.layout.real_sizes()
            {
                return Err(TabpfnError::Witness(format!(
                    "{} of {} for a node of {}",
                    n.name,
                    t.layout().describe(),
                    n.layout.describe()
                )));
            }
            w.insert(&n.name, Tensor::new(n.layout.clone(), t.into_evals())?);
        }
    }
    Ok(())
}
