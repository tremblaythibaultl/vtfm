//! The integer primitives of the v1 and v2 semantics: one method per operation of
//! the Python `ops` object, under the same site keys. Which of the two runs is read
//! from the parameter file: v2 differs by the shift and clamp of the query and key
//! layers, a score shift of 0, an exponential table indexed by the input shifted
//! right, and the softmax division deferred to the attention output. Every method computes on `i64`
//! with checked arithmetic, which panics naming the site on overflow, clamps its
//! output to the calibrated width of the site where the Python does, records the
//! widest value seen and hands the result to the trace sink.

use std::collections::BTreeMap;
use std::time::Instant;

use rayon::prelude::*;
use thiserror::Error;

use super::export::{Layer, Params};
use super::tensor::{IntTensor, signed_bits};
use super::trace::{TraceError, TraceSink};

#[derive(Debug, Error)]
pub enum ModelError {
    #[error(transparent)]
    Trace(#[from] Box<TraceError>),
    #[error("no clamp width for {0}")]
    MissingClamp(String),
    #[error("no linear layer {0}")]
    MissingLayer(String),
    #[error("{0}")]
    Shape(String),
    #[error("unsupported configuration: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;

#[cold]
#[inline(never)]
fn overflow(site: &str) -> ! {
    panic!("integer overflow at {site}")
}

#[inline]
fn mul_add(site: &str, acc: i64, a: i64, b: i64) -> i64 {
    a.checked_mul(b)
        .and_then(|p| acc.checked_add(p))
        .unwrap_or_else(|| overflow(site))
}

/// Floor division by a positive divisor, as Python's `//`.
pub fn floor_div(a: i64, b: i64) -> i64 {
    assert!(b > 0);
    a.div_euclid(b)
}

/// `x · 2^shift` for a negative `shift`, `x / 2^shift` rounded down otherwise.
pub fn shift(site: &str, x: i64, shift: i32) -> i64 {
    if shift >= 0 {
        x >> shift
    } else {
        let s = (-shift) as u32;
        let y = x.checked_shl(s).unwrap_or_else(|| overflow(site));
        if y >> s != x {
            overflow(site)
        }
        y
    }
}

/// Exact `floor(sqrt(q))`.
pub fn isqrt(q: i64) -> i64 {
    assert!(q >= 0);
    let r = (q as u64).isqrt() as i64;
    debug_assert!(r * r <= q && (r + 1) * (r + 1) > q);
    r
}

/// The widest values seen at one site, over every call.
#[derive(Clone, Debug, Default)]
pub struct SiteStats {
    /// Number of output values.
    pub count: usize,
    /// Largest magnitude of an output before the clamp.
    pub max_abs: i64,
    pub clamp_bits: Option<u32>,
    /// Number of output values which the clamp changed.
    pub clips: usize,
    /// Named extrema of the intermediate values: `acc` (the accumulator before the
    /// rescale), `neg` and `sum` (max − score and the row sum of a softmax),
    /// `square_sum`, `variance_max`, `variance_min` and `product` (LayerNorm).
    pub extra: BTreeMap<&'static str, i64>,
}

impl SiteStats {
    /// Bits of the widest output, sign included.
    pub fn bits(&self) -> u32 {
        signed_bits(self.max_abs)
    }

    /// Fold the statistics of another call sequence of the same site into these.
    pub fn merge(&mut self, other: &SiteStats) {
        self.count += other.count;
        self.max_abs = self.max_abs.max(other.max_abs);
        self.clips += other.clips;
        self.clamp_bits = self.clamp_bits.or(other.clamp_bits);
        for (&name, &value) in &other.extra {
            if name == "variance_min" {
                self.update_min(name, value);
            } else {
                self.update_max(name, value);
            }
        }
    }

    fn update_max(&mut self, name: &'static str, value: i64) {
        let entry = self.extra.entry(name).or_insert(value);
        *entry = (*entry).max(value);
    }

    fn update_min(&mut self, name: &'static str, value: i64) {
        let entry = self.extra.entry(name).or_insert(value);
        *entry = (*entry).min(value);
    }
}

/// The primitives, bound to the parameters and to a trace sink.
pub struct Ops<'a> {
    pub params: &'a Params,
    sink: &'a mut dyn TraceSink,
    /// Per `site:op` key.
    pub stats: BTreeMap<String, SiteStats>,
    /// The time of each primitive, of the clamps and of the sink (`ZKTFM_PROFILE`).
    pub times: crate::profile::Parts,
}

impl<'a> Ops<'a> {
    pub fn new(params: &'a Params, sink: &'a mut dyn TraceSink) -> Result<Self> {
        let (f, ln) = (&params.formats, &params.layernorm);
        let ln_rounding = params.config["layernorm"]["rounding"].as_str();
        if f.rounding != "floor" || ln.rsqrt != "exact" || ln_rounding != Some("floor") {
            return Err(ModelError::Unsupported(
                "the model implements floor rounding and the exact rsqrt only".into(),
            ));
        }
        if ln.rsqrt_bits > 31 || ln.mantissa_bits > 30 {
            return Err(ModelError::Unsupported("rsqrt widths".into()));
        }
        Ok(Self {
            params,
            sink,
            stats: BTreeMap::new(),
            times: crate::profile::Parts::default(),
        })
    }

    fn clamp_bits(&self, key: &str) -> Result<u32> {
        self.params
            .clamp_bits
            .get(key)
            .copied()
            .ok_or_else(|| ModelError::MissingClamp(key.to_string()))
    }

    fn layer(&self, site: &str) -> Result<&'a Layer> {
        self.params
            .layers
            .get(site)
            .ok_or_else(|| ModelError::MissingLayer(site.to_string()))
    }

    fn stat(&mut self, key: &str) -> &mut SiteStats {
        if !self.stats.contains_key(key) {
            self.stats.insert(key.to_string(), SiteStats::default());
        }
        self.stats.get_mut(key).unwrap()
    }

    /// Clamp (when the site has a width), record and trace an output.
    fn finish(
        &mut self,
        key: &str,
        shape: Vec<usize>,
        mut data: Vec<i64>,
        clamp: bool,
    ) -> Result<IntTensor> {
        let bits = if clamp {
            Some(self.clamp_bits(key)?)
        } else {
            None
        };
        let start = Instant::now();
        let (max_abs, clips) = match bits {
            Some(b) => clamp_into(b, &mut data),
            None => (max_abs(&data), 0),
        };
        self.times.add("clamp", start);
        let stat = self.stat(key);
        stat.count += data.len();
        stat.max_abs = stat.max_abs.max(max_abs);
        stat.clips += clips;
        stat.clamp_bits = bits;
        let tensor = IntTensor::new(shape, data);
        let start = Instant::now();
        self.sink.record(key, &tensor)?;
        self.times.add("sink", start);
        Ok(tensor)
    }

    /// A model input or public constant, already on the grid and clamped.
    pub fn input(&mut self, site: &str, x: &IntTensor) -> Result<IntTensor> {
        self.finish(
            &format!("{site}:input"),
            x.shape.clone(),
            x.data.clone(),
            true,
        )
    }

    /// `floor((x · Wᵀ + b) / 2^shift)` on the last axis, with the layer of this site.
    pub fn linear(&mut self, site: &str, x: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:linear");
        let start = Instant::now();
        let layer = self.layer(site)?;
        let (out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
        if x.last_dim() != n_in {
            return Err(ModelError::Shape(format!(
                "{key}: input {:?} against weights {:?}",
                x.shape, layer.weight.shape
            )));
        }
        let rows = x.len() / n_in;
        let mut acc = vec![0i64; rows * out];
        let bias = layer.bias.as_ref().map(|b| &b.data[..]);
        let fast = fits(&x.data, &layer.weight.data, n_in);
        let acc_max = acc
            .par_chunks_mut(out)
            .enumerate()
            .map(|(r, acc_row)| {
                let x_row = &x.data[r * n_in..(r + 1) * n_in];
                let mut m = 0u64;
                for (o, a) in acc_row.iter_mut().enumerate() {
                    let w = &layer.weight.data[o * n_in..(o + 1) * n_in];
                    let mut v = if fast {
                        dot_wrapping(x_row, w)
                    } else {
                        dot(&key, x_row, w)
                    };
                    if let Some(b) = bias {
                        v = v.checked_add(b[o]).unwrap_or_else(|| overflow(&key));
                    }
                    *a = v;
                    m = m.max(v.unsigned_abs());
                }
                m
            })
            .max()
            .unwrap_or(0);
        let shift = layer.shift;
        acc.par_iter_mut().for_each(|v| *v >>= shift);
        self.stat(&key).update_max("acc", to_i64(acc_max));
        let mut shape = x.shape.clone();
        *shape.last_mut().unwrap() = out;
        self.times.add("linear", start);
        self.finish(&key, shape, acc, true)
    }

    /// `a + b`, where `b` may have the shape of a suffix of `a`'s and is then
    /// repeated over the leading axes.
    pub fn add(&mut self, site: &str, a: &IntTensor, b: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:add");
        let start = Instant::now();
        if a.ndim() < b.ndim() || a.shape[a.ndim() - b.ndim()..] != b.shape[..] {
            return Err(ModelError::Shape(format!(
                "{key}: {:?} + {:?}",
                a.shape, b.shape
            )));
        }
        let data: Vec<i64> = a
            .data
            .par_iter()
            .enumerate()
            .map(|(i, &x)| {
                x.checked_add(b.data[i % b.len()])
                    .unwrap_or_else(|| overflow(&key))
            })
            .collect();
        self.times.add("add", start);
        self.finish(&key, a.shape.clone(), data, true)
    }

    /// `floor(q · kᵀ / 2^score_shift)` over the head dimension, batched over the
    /// leading axes; `k` may have one batch for all of `q`'s.
    pub fn scores(&mut self, site: &str, q: &IntTensor, k: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:scores");
        let start = Instant::now();
        let (mut acc, shape, acc_max) = matmul_nt(&key, q, k)?;
        let shift = self.params.formats.score_shift;
        acc.par_iter_mut().for_each(|v| *v >>= shift);
        self.stat(&key).update_max("acc", acc_max);
        self.times.add("scores", start);
        self.finish(&key, shape, acc, true)
    }

    /// Softmax over the last axis by table: `e_i = T[(max − s_i) >> shift]`, then
    /// `p_i = floor(2^16 e_i / Σ e)`. Under the deferred division of v2 the result is
    /// the exponentials `e_i` themselves (the output softmax of the head still
    /// divides), and `attend` divides by their sum.
    pub fn softmax(&mut self, site: &str, s: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:softmax");
        let start = Instant::now();
        let (table, table_shift): (&[i64], u32) = if site == "output" {
            (&self.params.exp_head, self.params.tables.exp_head.shift)
        } else {
            (&self.params.exp_body, self.params.tables.exp_body.shift)
        };
        let deferred = self.params.formats.deferred_division && site != "output";
        let size = table.len() - 1;
        let prob_bits = self.params.formats.prob_frac_bits;
        let n = s.last_dim();
        if n == 0 {
            return Err(ModelError::Shape(format!("{key}: empty row")));
        }
        let mut p = vec![0i64; s.len()];
        let (neg_max, sum_max) = p
            .par_chunks_mut(n)
            .enumerate()
            .map(|(r, p_row)| {
                let s_row = &s.data[r * n..(r + 1) * n];
                let max = *s_row.iter().max().unwrap();
                let mut sum = 0i64;
                let mut neg_max = 0i64;
                for (e, &v) in p_row.iter_mut().zip(s_row) {
                    let neg = max.checked_sub(v).unwrap_or_else(|| overflow(&key));
                    neg_max = neg_max.max(neg);
                    *e = table[((neg >> table_shift) as usize).min(size)];
                    sum = sum.checked_add(*e).unwrap_or_else(|| overflow(&key));
                }
                if sum == 0 {
                    overflow(&key);
                }
                if !deferred {
                    for e in p_row.iter_mut() {
                        *e = e
                            .checked_mul(1i64 << prob_bits)
                            .unwrap_or_else(|| overflow(&key))
                            / sum;
                    }
                }
                (neg_max, sum)
            })
            .reduce(|| (0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let stat = self.stat(&key);
        stat.update_max("neg", neg_max);
        stat.update_max("sum", sum_max);
        self.times.add("softmax", start);
        self.finish(&key, s.shape.clone(), p, false)
    }

    /// `floor(p · v / 2^attend_shift)`, batched over the leading axes; `v` may have
    /// one batch for all of `p`'s. Under the deferred division of v2, `p` holds the
    /// unnormalised exponentials and each output is `floor(Σ_j e_j v_j / Σ_j e_j)`,
    /// brought from the stream format to the attention-output format by shifting the
    /// numerator or the divisor first, as `qtab.quant.QuantOps._attend_deferred`.
    pub fn attend(&mut self, site: &str, p: &IntTensor, v: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:attend");
        let start = Instant::now();
        let (mut acc, shape, acc_max) = matmul_nn(&key, p, v)?;
        let formats = &self.params.formats;
        if formats.deferred_division {
            let (f, a) = (
                formats.stream_frac_bits as i32,
                formats.attn_out_frac_bits as i32,
            );
            // A shift of −b is an exact left shift by b: the divisor moves when the
            // stream is finer than the attention output, the numerator otherwise.
            let (num_shift, den_shift) = if f >= a { (0, a - f) } else { (f - a, 0) };
            let (keys, d) = (p.last_dim(), v.last_dim());
            let sums: Vec<i64> = p
                .data
                .par_chunks(keys)
                .map(|row| {
                    row.iter()
                        .try_fold(0i64, |s, &e| s.checked_add(e))
                        .unwrap_or_else(|| overflow(&key))
                })
                .collect();
            acc.par_chunks_mut(d)
                .zip(sums.par_iter())
                .for_each(|(out_row, &sum)| {
                    if sum <= 0 {
                        overflow(&key);
                    }
                    let den = shift(&key, sum, den_shift);
                    for o in out_row.iter_mut() {
                        *o = floor_div(shift(&key, *o, num_shift), den);
                    }
                });
        } else {
            let attend_shift = formats.attend_shift;
            acc.par_iter_mut().for_each(|x| *x >>= attend_shift);
        }
        self.stat(&key).update_max("acc", acc_max);
        self.times.add("attend", start);
        self.finish(&key, shape, acc, true)
    }

    /// `T_gelu[x + bound]`, the identity at and above `bound` and 0 below `−bound`.
    pub fn gelu(&mut self, site: &str, x: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:gelu");
        let start = Instant::now();
        let table = &self.params.gelu;
        let bound = self
            .params
            .tables
            .gelu
            .bound
            .ok_or_else(|| ModelError::Unsupported("GELU table without a bound".into()))?;
        let data: Vec<i64> = x
            .data
            .par_iter()
            .map(|&v| {
                if v >= bound {
                    v
                } else if v < -bound {
                    0
                } else {
                    table[(v + bound) as usize]
                }
            })
            .collect();
        self.times.add("gelu", start);
        self.finish(&key, x.shape.clone(), data, false)
    }

    /// Integer LayerNorm over the last axis, with the exact reciprocal square root.
    pub fn layernorm(&mut self, site: &str, x: &IntTensor) -> Result<IntTensor> {
        let key = format!("{site}:layernorm");
        let start = Instant::now();
        let ln = &self.params.layernorm;
        let width = ln.width;
        if x.last_dim() != width {
            return Err(ModelError::Shape(format!(
                "{key}: width {} is not {width}",
                x.last_dim()
            )));
        }
        let frac = self.params.formats.stream_frac_bits as i32;
        let (t, k, eps) = (ln.rsqrt_bits as i32, ln.mantissa_bits as i32, ln.eps_int);
        let mut out = vec![0i64; x.len()];
        let extrema = out
            .par_chunks_mut(width)
            .enumerate()
            .map(|(r, y)| {
                let row = &x.data[r * width..(r + 1) * width];
                layernorm_token(&key, row, width as i64, eps, k, t, frac, y)
            })
            .reduce(LayerNormExtrema::default, |a, b| LayerNormExtrema {
                square_sum: a.square_sum.max(b.square_sum),
                variance_max: a.variance_max.max(b.variance_max),
                variance_min: a.variance_min.min(b.variance_min),
                product: a.product.max(b.product),
            });
        let stat = self.stat(&key);
        stat.update_max("square_sum", extrema.square_sum);
        stat.update_max("variance_max", extrema.variance_max);
        stat.update_min("variance_min", extrema.variance_min);
        stat.update_max("product", extrema.product);
        self.times.add("layernorm", start);
        self.finish(&key, x.shape.clone(), out, true)
    }
}

struct LayerNormExtrema {
    square_sum: i64,
    variance_max: i64,
    variance_min: i64,
    product: i64,
}

impl Default for LayerNormExtrema {
    fn default() -> Self {
        Self {
            square_sum: 0,
            variance_max: 0,
            variance_min: i64::MAX,
            product: 0,
        }
    }
}

/// The statistics of one token of a LayerNorm, the witnesses of its relations in the
/// plan, Section 5: the total and the mean, the sum of squares and the variance, the
/// even exponent `s` and the mantissa `m` with `variance ≈ m · 2^s`, and the exact
/// reciprocal square root `r = ⌊2^t / √m⌋`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerNormStats {
    pub total: i64,
    pub mean: i64,
    pub square_sum: i64,
    pub variance: i64,
    pub exponent: i32,
    pub mantissa: i64,
    pub rsqrt: i64,
}

/// The statistics of one token, as `qtab.intfuncs.layernorm` computes them.
pub fn layernorm_stats(
    site: &str,
    x: &[i64],
    eps: i64,
    mantissa_bits: i32,
    t: i32,
) -> LayerNormStats {
    let width = x.len() as i64;
    let total = x
        .iter()
        .try_fold(0i64, |acc, &v| acc.checked_add(v))
        .unwrap_or_else(|| overflow(site));
    let mean = floor_div(total, width);
    let mut square_sum = 0i64;
    for &v in x {
        let c = v.checked_sub(mean).unwrap_or_else(|| overflow(site));
        square_sum = mul_add(site, square_sum, c, c);
    }
    let variance = (floor_div(square_sum, width)
        .checked_add(eps)
        .unwrap_or_else(|| overflow(site)))
    .max(1);
    // variance = m · 2^s with s even and 2^(k−2) ≤ m < 2^k, the low bits dropped.
    let bits = 64 - variance.leading_zeros() as i32;
    let mut s = bits - mantissa_bits;
    s += s & 1;
    let m = shift(site, variance, s);
    debug_assert!(m >= 1 << (mantissa_bits - 2) && m < 1 << mantissa_bits);
    LayerNormStats {
        total,
        mean,
        square_sum,
        variance,
        exponent: s,
        mantissa: m,
        rsqrt: isqrt((1i64 << (2 * t)) / m),
    }
}

/// One token: the statistics, the centred values and the rescaled product.
#[allow(clippy::too_many_arguments)]
fn layernorm_token(
    site: &str,
    x: &[i64],
    width: i64,
    eps: i64,
    mantissa_bits: i32,
    t: i32,
    frac: i32,
    out: &mut [i64],
) -> LayerNormExtrema {
    debug_assert_eq!(x.len() as i64, width);
    let stats = layernorm_stats(site, x, eps, mantissa_bits, t);
    let (r, s) = (stats.rsqrt, stats.exponent);
    let out_shift = t + s / 2 - frac;
    let mut product_max = 0i64;
    for (o, &v) in out.iter_mut().zip(x) {
        let c = v - stats.mean;
        let product = c.checked_mul(r).unwrap_or_else(|| overflow(site));
        product_max = product_max.max(product.abs());
        *o = shift(site, product, out_shift);
    }
    LayerNormExtrema {
        square_sum: stats.square_sum,
        variance_max: stats.variance,
        variance_min: stats.variance,
        product: product_max,
    }
}

#[inline]
fn dot(site: &str, a: &[i64], b: &[i64]) -> i64 {
    let mut acc = 0i64;
    for (&x, &w) in a.iter().zip(b) {
        acc = mul_add(site, acc, x, w);
    }
    acc
}

/// Whether no sum of `terms` products of a value of `a` by a value of `b` overflows:
/// the largest magnitudes of the two bound every partial sum. The products of such
/// operands are then summed without the checks (`dot_wrapping`), which no term can
/// trip, so that the compiler vectorises them; the sums are the same integers.
fn fits(a: &[i64], b: &[i64], terms: usize) -> bool {
    let max = |data: &[i64]| -> u128 {
        data.par_iter()
            .with_min_len(1 << 12)
            .map(|v| v.unsigned_abs())
            .max()
            .unwrap_or(0)
            .into()
    };
    max(a)
        .checked_mul(max(b))
        .and_then(|p| p.checked_mul(terms as u128))
        .is_some_and(|bound| bound <= i64::MAX as u128)
}

/// `dot` for operands which `fits` clears.
#[inline]
fn dot_wrapping(a: &[i64], b: &[i64]) -> i64 {
    a.iter()
        .zip(b)
        .fold(0i64, |acc, (&x, &w)| acc.wrapping_add(x.wrapping_mul(w)))
}

fn to_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn max_abs(data: &[i64]) -> i64 {
    to_i64(data.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0))
}

/// Saturate to the signed range of `bits` bits; returns the largest magnitude before
/// the clamp and the number of values changed.
fn clamp_into(bits: u32, data: &mut [i64]) -> (i64, usize) {
    let hi = (1i64 << (bits - 1)) - 1;
    let lo = -(1i64 << (bits - 1));
    let (max, clips) = data
        .par_iter_mut()
        .map(|v| {
            let m = v.unsigned_abs();
            if *v > hi {
                *v = hi;
                (m, 1usize)
            } else if *v < lo {
                *v = lo;
                (m, 1)
            } else {
                (m, 0)
            }
        })
        .reduce(|| (0, 0), |a, b| (a.0.max(b.0), a.1 + b.1));
    (to_i64(max), clips)
}

/// `out[.., i, j] = Σ_d a[.., i, d] · b[.., j, d]` with the batch of `b` equal to that
/// of `a` or to one. Returns the accumulators, their shape and their largest magnitude.
fn matmul_nt(site: &str, a: &IntTensor, b: &IntTensor) -> Result<(Vec<i64>, Vec<usize>, i64)> {
    let n = a.ndim();
    if n < 2 || b.ndim() != n || a.shape[n - 1] != b.shape[n - 1] {
        return Err(ModelError::Shape(format!(
            "{site}: {:?} · {:?}ᵀ",
            a.shape, b.shape
        )));
    }
    let (sq, d, sk) = (a.shape[n - 2], a.shape[n - 1], b.shape[n - 2]);
    let batch_a: usize = a.shape[..n - 2].iter().product();
    let batch_b: usize = b.shape[..n - 2].iter().product();
    if batch_b != batch_a && batch_b != 1 {
        return Err(ModelError::Shape(format!(
            "{site}: batch {:?} against {:?}",
            a.shape, b.shape
        )));
    }
    let mut out = vec![0i64; batch_a * sq * sk];
    let fast = fits(&a.data, &b.data, d);
    let max = out
        .par_chunks_mut(sk)
        .enumerate()
        .map(|(row, out_row)| {
            let a_row = &a.data[row * d..(row + 1) * d];
            let b_base = if batch_b == 1 { 0 } else { (row / sq) * sk * d };
            let mut m = 0u64;
            for (j, o) in out_row.iter_mut().enumerate() {
                let b_row = &b.data[b_base + j * d..b_base + (j + 1) * d];
                let v = if fast {
                    dot_wrapping(a_row, b_row)
                } else {
                    dot(site, a_row, b_row)
                };
                *o = v;
                m = m.max(v.unsigned_abs());
            }
            m
        })
        .max()
        .unwrap_or(0);
    let mut shape = a.shape[..n - 2].to_vec();
    shape.extend([sq, sk]);
    Ok((out, shape, to_i64(max)))
}

/// `out[.., i, d] = Σ_j p[.., i, j] · v[.., j, d]` with the batch of `v` equal to that
/// of `p` or to one.
fn matmul_nn(site: &str, p: &IntTensor, v: &IntTensor) -> Result<(Vec<i64>, Vec<usize>, i64)> {
    let n = p.ndim();
    if n < 2 || v.ndim() != n || p.shape[n - 1] != v.shape[n - 2] {
        return Err(ModelError::Shape(format!(
            "{site}: {:?} · {:?}",
            p.shape, v.shape
        )));
    }
    let (sq, sk, d) = (p.shape[n - 2], p.shape[n - 1], v.shape[n - 1]);
    let batch_p: usize = p.shape[..n - 2].iter().product();
    let batch_v: usize = v.shape[..n - 2].iter().product();
    if batch_v != batch_p && batch_v != 1 {
        return Err(ModelError::Shape(format!(
            "{site}: batch {:?} against {:?}",
            p.shape, v.shape
        )));
    }
    let mut out = vec![0i64; batch_p * sq * d];
    let fast = fits(&p.data, &v.data, sk);
    let max = out
        .par_chunks_mut(d)
        .enumerate()
        .map(|(row, out_row)| {
            let p_row = &p.data[row * sk..(row + 1) * sk];
            let v_base = if batch_v == 1 { 0 } else { (row / sq) * sk * d };
            for (j, &pj) in p_row.iter().enumerate() {
                if pj == 0 {
                    continue;
                }
                let v_row = &v.data[v_base + j * d..v_base + (j + 1) * d];
                if fast {
                    for (o, &vj) in out_row.iter_mut().zip(v_row) {
                        *o = o.wrapping_add(pj.wrapping_mul(vj));
                    }
                } else {
                    for (o, &vj) in out_row.iter_mut().zip(v_row) {
                        *o = mul_add(site, *o, pj, vj);
                    }
                }
            }
            out_row.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    let mut shape = p.shape[..n - 2].to_vec();
    shape.extend([sq, d]);
    Ok((out, shape, to_i64(max)))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::model::export::TraceEntry;
    use crate::model::export::{Arch, Formats, LayerNorm, TableMeta, Tables};
    use crate::model::trace::{NullSink, TraceResult};

    /// Keeps the key, the shape and the digest of every operation, as the export does.
    #[derive(Default)]
    struct DigestSink {
        entries: Vec<TraceEntry>,
    }

    impl TraceSink for DigestSink {
        fn record(&mut self, key: &str, tensor: &IntTensor) -> TraceResult<()> {
            self.entries.push(TraceEntry(
                key.to_string(),
                tensor.shape.clone(),
                tensor.digest(),
            ));
            Ok(())
        }
    }

    /// Parameters of a toy model: one linear layer of 3 → 2 with a bias and a shift
    /// of 1, a LayerNorm of width 4, an exponential table of 4 entries and a GELU
    /// table over [−4, 4). The hand values below were computed with
    /// `qtab.intfuncs` on the same inputs.
    fn params() -> Params {
        let mut layers = BTreeMap::new();
        layers.insert(
            "lin".to_string(),
            Layer {
                weight: IntTensor::new(vec![2, 3], vec![1, 2, 3, -1, 0, 1]),
                bias: Some(IntTensor::new(vec![2], vec![1, -1])),
                shift: 1,
                weight_bits: 3,
                clamp_bits: 4,
                out_frac_bits: 12,
            },
        );
        let clamp_bits: BTreeMap<String, u32> = [
            ("lin:linear", 4),
            ("a:add", 4),
            ("sc:scores", 20),
            ("at:attend", 20),
            ("ln:layernorm", 20),
            ("in:input", 8),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        Params {
            config_name: "toy".into(),
            config_hash: String::new(),
            config: serde_json::json!({"layernorm": {"rounding": "floor"}}),
            checkpoint: String::new(),
            checkpoint_sha256: String::new(),
            arch: Arch {
                E: 4,
                H: 2,
                D: 2,
                L: 1,
                X: 4,
                n_out: 2,
                features_per_group: 2,
                max_groups: 1,
            },
            formats: Formats {
                stream_frac_bits: 12,
                score_frac_bits: 4,
                attn_out_frac_bits: 12,
                exp_out_frac_bits: 16,
                prob_frac_bits: 16,
                score_shift: 20,
                attend_shift: 16,
                rounding: "floor".into(),
                qk_frac_bits: None,
                deferred_division: false,
            },
            layernorm: LayerNorm {
                width: 4,
                eps_int: 168,
                mantissa_bits: 24,
                rsqrt_bits: 31,
                rsqrt: "exact".into(),
            },
            tables: Tables {
                exp_body: TableMeta {
                    size: 4,
                    bound: None,
                    shift: 0,
                },
                exp_head: TableMeta {
                    size: 4,
                    bound: None,
                    shift: 0,
                },
                gelu: TableMeta {
                    size: 8,
                    bound: Some(4),
                    shift: 0,
                },
            },
            layers,
            column_embeddings: IntTensor::new(vec![1, 4], vec![0; 4]),
            exp_body: vec![65536, 1000, 10, 1, 0],
            exp_head: vec![65536, 500, 5, 1, 0],
            gelu: (100..108).collect(),
            clamp_bits,
            hidden: None,
        }
    }

    #[test]
    fn shifts_and_divisions_round_down() {
        assert_eq!(shift("t", -7, 1), -4);
        assert_eq!(shift("t", -1, 3), -1);
        assert_eq!(shift("t", 7, 1), 3);
        assert_eq!(shift("t", 5, -2), 20);
        assert_eq!(shift("t", -5, -2), -20);
        assert_eq!(floor_div(-7, 192), -1);
        assert_eq!(floor_div(-193, 192), -2);
        assert_eq!(floor_div(-192, 192), -1);
        assert_eq!(floor_div(191, 192), 0);
    }

    #[test]
    #[should_panic(expected = "integer overflow at t")]
    fn left_shift_which_loses_bits_panics() {
        shift("t", 1 << 62, -2);
    }

    #[test]
    #[should_panic(expected = "integer overflow at dot")]
    fn dot_overflow_panics() {
        dot("dot", &[1 << 40, 1 << 40], &[1 << 30, 1 << 30]);
    }

    /// The bound which clears operands of the checks is exact at its edge, and the
    /// unchecked sums are those of the checked ones.
    #[test]
    fn unchecked_products_are_the_checked_ones() {
        assert!(fits(&[i64::MAX], &[-1], 1));
        assert!(!fits(&[i64::MAX], &[1], 2));
        assert!(!fits(&[i64::MIN], &[1], 1));
        assert!(!fits(&[1 << 31], &[-(1 << 31)], 2));
        assert!(fits(&[1 << 31], &[(1 << 31) - 1], 2));
        assert!(fits(&[], &[5], 3));
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bits: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> (64 - bits)) as i64 - (1i64 << (bits - 1))
        };
        let a: Vec<i64> = (0..6 * 37).map(|_| next(24)).collect();
        let b: Vec<i64> = (0..5 * 37).map(|_| next(30)).collect();
        assert!(fits(&a, &b, 37));
        assert_eq!(
            dot_wrapping(&a[..37], &b[..37]),
            dot("dot", &a[..37], &b[..37])
        );
        // The two products of the attention, against the sums written out.
        let (ta, tb) = (
            IntTensor::new(vec![6, 37], a.clone()),
            IntTensor::new(vec![5, 37], b.clone()),
        );
        let (nt, shape, _) = matmul_nt("s", &ta, &tb).unwrap();
        assert_eq!(shape, [6, 5]);
        for i in 0..6 {
            for j in 0..5 {
                let expected: i64 = (0..37).map(|d| a[i * 37 + d] * b[j * 37 + d]).sum();
                assert_eq!(nt[i * 5 + j], expected);
            }
        }
        let tp = IntTensor::new(vec![6, 37], a.clone());
        let tv = IntTensor::new(vec![37, 5], b.clone());
        let (nn, shape, _) = matmul_nn("s", &tp, &tv).unwrap();
        assert_eq!(shape, [6, 5]);
        for i in 0..6 {
            for d in 0..5 {
                let expected: i64 = (0..37).map(|j| a[i * 37 + j] * b[j * 5 + d]).sum();
                assert_eq!(nn[i * 5 + d], expected);
            }
        }
    }

    /// Operands which the bound does not clear keep the checks.
    #[test]
    #[should_panic(expected = "integer overflow at s")]
    fn product_overflow_panics() {
        let a = IntTensor::new(vec![1, 2], vec![1 << 40, 1 << 40]);
        let b = IntTensor::new(vec![1, 2], vec![1 << 30, 1 << 30]);
        let _ = matmul_nt("s", &a, &b);
    }

    #[test]
    fn rsqrt_is_exact_at_the_edges() {
        for (m, expected) in [
            (1i64 << 22, 1048576i64),
            ((1 << 22) + 1, 1048575),
            (1 << 23, 741455),
            ((1 << 24) - 1, 524288),
        ] {
            let r = isqrt((1i64 << 62) / m);
            assert_eq!(r, expected);
            let (r, m) = (r as i128, m as i128);
            assert!(r * r * m <= 1 << 62);
            assert!((r + 1) * (r + 1) * m > 1 << 62);
            assert!(r <= 1 << 20);
        }
    }

    #[test]
    fn clamp_counts_the_clipped_values() {
        let mut data = vec![7, 8, -8, -9, 0];
        let (max_abs, clips) = clamp_into(4, &mut data);
        assert_eq!(data, vec![7, 7, -8, -8, 0]);
        assert_eq!((max_abs, clips), (9, 2));
    }

    #[test]
    fn linear_shifts_clamps_and_traces() {
        let params = params();
        let mut sink = DigestSink::default();
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        // Row 0: acc = [1 + 4 + 9 + 1, −1 + 3 − 1] = [15, 1] → >> 1 = [7, 0], at the
        // clamp. Row 1: acc = [61, −1] → [30, −1] and 30 clips to 7.
        let x = IntTensor::new(vec![2, 3], vec![1, 2, 3, 10, 10, 10]);
        let y = ops.linear("lin", &x).unwrap();
        assert_eq!(y.shape, vec![2, 2]);
        assert_eq!(y.data, vec![7, 0, 7, -1]);
        let stat = &ops.stats["lin:linear"];
        assert_eq!((stat.clips, stat.max_abs, stat.extra["acc"]), (1, 30, 61));
        assert!(matches!(
            ops.linear("nope", &x),
            Err(ModelError::MissingLayer(_))
        ));
        drop(ops);
        assert_eq!(sink.entries.len(), 1);
        assert_eq!(sink.entries[0].0, "lin:linear");
    }

    #[test]
    fn add_broadcasts_a_suffix_and_needs_a_clamp() {
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        let a = IntTensor::new(vec![2, 2], vec![1, 2, 3, 4]);
        let b = IntTensor::new(vec![2], vec![10, -10]);
        assert_eq!(ops.add("a", &a, &b).unwrap().data, vec![7, -8, 7, -6]);
        assert!(matches!(
            ops.add("unknown", &a, &b),
            Err(ModelError::MissingClamp(_))
        ));
    }

    #[test]
    fn softmax_by_table_matches_the_hand_case() {
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        let s = IntTensor::new(vec![1, 4], vec![3, 0, 1, -10]);
        let p = ops.softmax("sc", &s).unwrap();
        assert_eq!(p.data, vec![65525, 0, 9, 0]);
        let stat = &ops.stats["sc:softmax"];
        assert_eq!((stat.extra["neg"], stat.extra["sum"]), (13, 65547));
        // The output softmax uses the head table: e = [65536, 1, 5, 0].
        let p = ops.softmax("output", &s).unwrap();
        let sum = 65536 + 1 + 5;
        assert_eq!(
            p.data,
            vec![(65536 << 16) / sum, (1 << 16) / sum, (5 << 16) / sum, 0]
        );
        assert_eq!(ops.stats["output:softmax"].extra["sum"], sum);
    }

    /// The toy parameters under the v2 arithmetisation: the body table indexed by
    /// `(max − s) >> 1`, no per-pair division, queries and keys at 8 fractional bits.
    fn params_v2() -> Params {
        let mut params = params();
        params.formats.deferred_division = true;
        params.formats.qk_frac_bits = Some(8);
        params.tables.exp_body.shift = 1;
        params
    }

    #[test]
    fn deferred_softmax_and_attend_match_the_hand_case() {
        let params = params_v2();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        // max − s = [0, 3, 2, 13] → indices [0, 1, 1, 6 → 4] → e = [65536, 1000, 1000, 0],
        // returned as they are: no division per pair.
        let s = IntTensor::new(vec![1, 1, 4], vec![3, 0, 1, -10]);
        let e = ops.softmax("sc", &s).unwrap();
        assert_eq!(e.data, vec![65536, 1000, 1000, 0]);
        let stat = &ops.stats["sc:softmax"];
        assert_eq!((stat.extra["neg"], stat.extra["sum"]), (13, 67536));
        // Σ e·v = [279144, 558288], divided once per output by Σ e = 67536 → [4, 8].
        let v = IntTensor::new(vec![1, 4, 2], vec![4, 8, 16, 32, 1, 2, 100, 200]);
        let o = ops.attend("at", &e, &v).unwrap();
        assert_eq!(o.shape, vec![1, 1, 2]);
        assert_eq!(o.data, vec![4, 8]);
        assert_eq!(ops.stats["at:attend"].extra["acc"], 558288);
        // The output softmax of the head still divides, from the head table.
        let p = ops.softmax("output", &s).unwrap();
        let sum = 65536 + 1 + 5;
        assert_eq!(
            p.data,
            vec![(65536 << 16) / sum, (1 << 16) / sum, (5 << 16) / sum, 0]
        );
        // Negative sums of values divide as Python's floor division: −279144 / 67536 = −5.
        let neg_v = IntTensor::new(vec![1, 4, 2], vec![-4, -8, -16, -32, -1, -2, -100, -200]);
        assert_eq!(ops.attend("at", &e, &neg_v).unwrap().data, vec![-5, -9]);
    }

    #[test]
    fn gelu_table_edges() {
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        let x = IntTensor::new(vec![6], vec![-5, -4, 3, 4, 100, 0]);
        let y = ops.gelu("g", &x).unwrap();
        assert_eq!(y.data, vec![0, 100, 107, 4, 100, 104]);
    }

    #[test]
    fn layernorm_with_a_negative_total() {
        // mean = floor(−7 / 4) = −2, variance = floor(39 / 4) + 168 = 177 = m · 2^−16
        // with m = 177 · 2^16, r = 630526, outputs = (c · r) >> 11.
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        let x = IntTensor::new(vec![1, 4], vec![-7, -1, 0, 1]);
        let y = ops.layernorm("ln", &x).unwrap();
        assert_eq!(y.data, vec![-1540, 307, 615, 923]);
        let stat = &ops.stats["ln:layernorm"];
        assert_eq!(stat.extra["square_sum"], 39);
        assert_eq!(stat.extra["variance_max"], 177);
        assert_eq!(stat.extra["product"], 3152630);
    }

    #[test]
    fn layernorm_with_an_odd_negative_exponent() {
        // mean = floor(−54 / 4) = −14, centred = [−29, 8, 9, 14], variance =
        // floor(1182 / 4) + 168 = 463, of 9 bits, so s = −15 rounds toward zero to
        // −14: m = 463 · 2¹⁴ = 7585792, r = 779703, outputs = (c · r) >> 12. Rounding
        // s to −16 instead gives m ≥ 2²⁴ and 2664 for the last output. The seven
        // exported runs never take this branch; this case alone fixes it.
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        let x = IntTensor::new(vec![1, 4], vec![-43, -6, -5, 0]);
        let y = ops.layernorm("ln", &x).unwrap();
        assert_eq!(y.data, vec![-5521, 1522, 1713, 2665]);
        let stat = &ops.stats["ln:layernorm"];
        assert_eq!(stat.extra["square_sum"], 1182);
        assert_eq!(stat.extra["variance_max"], 463);
        assert_eq!(stat.extra["product"], 22611387);
    }

    #[test]
    fn scores_and_attend_broadcast_the_keys() {
        let params = params();
        let mut sink = NullSink;
        let mut ops = Ops::new(&params, &mut sink).unwrap();
        // Two heads of one query each, one shared key batch of two keys.
        let q = IntTensor::new(vec![2, 1, 2], vec![1 << 10, 0, 0, 1 << 10]);
        let k = IntTensor::new(vec![1, 2, 2], vec![1 << 10, 0, 0, 1 << 11]);
        let s = ops.scores("sc", &q, &k).unwrap();
        assert_eq!(s.shape, vec![2, 1, 2]);
        assert_eq!(s.data, vec![1, 0, 0, 2]);
        let p = IntTensor::new(vec![2, 1, 2], vec![1 << 16, 0, 1 << 15, 1 << 15]);
        let v = IntTensor::new(vec![1, 2, 2], vec![4, 8, 16, 32]);
        let o = ops.attend("at", &p, &v).unwrap();
        assert_eq!(o.shape, vec![2, 1, 2]);
        assert_eq!(o.data, vec![4, 8, 10, 20]);
        assert!(
            ops.scores("sc", &q, &q.slice(0, 0, 1).reshape(vec![1, 2, 1]))
                .is_err()
        );
    }
}
