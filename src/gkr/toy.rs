//! The toy model of milestone M4 (plan, Section 7): one block of the v2 model in
//! miniature on `groups · tokens` tokens of `lanes` lanes. One deferred attention
//! of one head within each group, its residual addition, a LayerNorm, a two-layer
//! MLP with a GELU table and its residual addition:
//!
//! ```text
//! q, k, v = linear(x0)                      queries and keys at 8 fractional bits
//! e = T_exp[min((max − q · kᵀ) >> 7, 2^K)]  the scores are not rescaled
//! y = ⌊(e · v) / Σ e⌋                       the division deferred to the outputs
//! x1 = x0 + y,  x2 = LayerNorm(x1)
//! x3 = x2 + linear(GELU(linear(x2)))
//! ```
//!
//! The integers are those of `model::ops` on parameters built here: random weights
//! and biases, a decaying exponential table, a GELU-shaped table, and clamps
//! calibrated on the input as the model's are, one bit above the widest value. The
//! advice which the model does not output (the rescale remainders, the maxima, the
//! exponential remainders and selects, the division remainders, the LayerNorm
//! witnesses) is computed beside it in integers, and the graph is the
//! arithmetisation of Section 5 of the plan under v2. Nothing is computed in
//! floating point.

use std::collections::BTreeMap;

use p3_field::{Field, PrimeCharacteristicRing};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::graph::{Builder, CommitPolicy, Graph, Id, pow2, term, term_masked};
use super::witness::Witness;
use super::{GkrError, Result};
use crate::logup::{Grouping, Table};
use crate::model::export::{Arch, Formats, Layer, LayerNorm, TableMeta, Tables};
use crate::model::ops::{floor_div, isqrt, shift};
use crate::model::tensor::signed_bits;
use crate::model::{IntTensor, NullSink, Ops, Params};
use crate::poly::{F, Layout, Tensor};
use crate::sumcheck::matmul::Operand;

/// The sizes of a toy and the seed of its parameters and input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToyDims {
    pub groups: usize,
    pub tokens: usize,
    pub lanes: usize,
    pub hidden: usize,
    /// The exponential table has `2^exp_bits` entries and a trailing 0.
    pub exp_bits: u32,
    pub seed: u64,
}

impl ToyDims {
    /// Sizes which are not powers of two, for the tests of every padding.
    pub fn small() -> Self {
        Self {
            groups: 3,
            tokens: 5,
            lanes: 6,
            hidden: 10,
            exp_bits: 6,
            seed: 7,
        }
    }

    /// The acceptance size of the plan: 2^12 tokens, 64 groups of 64.
    pub fn acceptance() -> Self {
        Self {
            groups: 64,
            tokens: 64,
            lanes: 32,
            hidden: 64,
            exp_bits: 12,
            seed: 7,
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.groups * self.tokens
    }

    pub fn pairs(&self) -> usize {
        self.groups * self.tokens * self.tokens
    }
}

/// Fractional bits of the stream, of the queries and keys, and of the weights.
const FRAC: u32 = 12;
const QK_FRAC: u32 = 8;
const W_FRAC: u32 = 8;
/// The LayerNorm constants of the model.
const EPS: i64 = 168;
const MANTISSA: i32 = 24;
const RSQRT: i32 = 31;
/// The smallest exponent of the variance, which `EPS` guarantees.
const S_MIN: i32 = -16;
/// The GELU table is the identity above `C` and 0 below `−C`, `C = 2^FRAC`.
const GELU_C: i64 = 1 << FRAC;
const LINEARS: [&str; 5] = ["attn.q", "attn.k", "attn.v", "mlp.1", "mlp.2"];

/// `⌊v (v + C) / 2C⌋` on `[−C, C]`, the identity above and 0 below: GELU-shaped,
/// continuous, and independent of the range the table covers.
fn gelu(v: i64) -> i64 {
    if v > GELU_C {
        v
    } else if v < -GELU_C {
        0
    } else {
        floor_div(v * (v + GELU_C), 2 * GELU_C)
    }
}

/// `T[0] = 2^16`, `T[j] = T[j − 1] − ⌊T[j − 1] / 2^(K − 4)⌋`, which decays by about
/// `e^(−16)` over the table, and the trailing 0.
fn exp_table(bits: u32) -> Vec<i64> {
    let mut t = Vec::with_capacity((1 << bits) + 1);
    let mut v = 1i64 << 16;
    let c = bits.saturating_sub(4).max(1);
    for _ in 0..1usize << bits {
        t.push(v);
        v -= v >> c;
    }
    t.push(0);
    t
}

/// The model's outputs on the toy, site by site.
pub struct Forward {
    pub q: IntTensor,
    pub k: IntTensor,
    pub v: IntTensor,
    pub scores: IntTensor,
    pub e: IntTensor,
    pub y: IntTensor,
    pub x1: IntTensor,
    pub x2: IntTensor,
    pub u: IntTensor,
    pub gelu: IntTensor,
    pub z: IntTensor,
    pub x3: IntTensor,
}

/// The widths the graph reads from the calibrated parameters.
#[derive(Clone, Debug)]
pub struct Widths {
    pub clamp: BTreeMap<String, u32>,
    /// Bits of the widest variance, and the largest even exponent it allows.
    pub variance_bits: u32,
    pub s_max: i32,
    pub gelu_bound: i64,
}

pub struct Toy {
    pub dims: ToyDims,
    pub params: Params,
    pub x0: IntTensor,
    pub widths: Widths,
}

fn params(
    dims: &ToyDims,
    rng: &mut SmallRng,
    clamp: &BTreeMap<String, u32>,
    gelu_bound: i64,
) -> Params {
    let (e, x) = (dims.lanes, dims.hidden);
    let mut layers = BTreeMap::new();
    for site in LINEARS {
        let (n_in, n_out) = match site {
            "mlp.1" => (e, x),
            "mlp.2" => (x, e),
            _ => (e, e),
        };
        // Queries and keys at 8 fractional bits; smaller weights keep the scores in
        // the range of the exponential table, part of them beyond it.
        let (bound, shift) = match site {
            "attn.q" | "attn.k" => (1i64 << 6, W_FRAC + FRAC - QK_FRAC),
            _ => (1i64 << 7, W_FRAC),
        };
        let weight = IntTensor::new(
            vec![n_out, n_in],
            (0..n_in * n_out)
                .map(|_| rng.random_range(-bound..bound))
                .collect(),
        );
        let bias = IntTensor::new(
            vec![n_out],
            (0..n_out)
                .map(|_| rng.random_range(-(1i64 << 16)..1 << 16))
                .collect(),
        );
        let key = format!("{site}:linear");
        layers.insert(
            site.to_string(),
            Layer {
                weight,
                bias: Some(bias),
                shift,
                weight_bits: W_FRAC,
                clamp_bits: clamp[&key],
                out_frac_bits: if shift == W_FRAC { FRAC } else { QK_FRAC },
            },
        );
    }
    let exp = exp_table(dims.exp_bits);
    Params {
        config_name: "zktfm-toy".into(),
        config_hash: String::new(),
        config: serde_json::json!({"layernorm": {"rounding": "floor"}}),
        checkpoint: String::new(),
        checkpoint_sha256: String::new(),
        arch: Arch {
            E: e,
            H: 1,
            D: e,
            L: 1,
            X: x,
            n_out: 0,
            features_per_group: 1,
            max_groups: dims.groups,
        },
        formats: Formats {
            stream_frac_bits: FRAC,
            score_frac_bits: 2 * QK_FRAC,
            attn_out_frac_bits: FRAC,
            exp_out_frac_bits: 16,
            prob_frac_bits: 16,
            score_shift: 0,
            attend_shift: 0,
            rounding: "floor".into(),
            qk_frac_bits: Some(QK_FRAC),
            deferred_division: true,
        },
        layernorm: LayerNorm {
            width: e,
            eps_int: EPS,
            mantissa_bits: MANTISSA as u32,
            rsqrt_bits: RSQRT as u32,
            rsqrt: "exact".into(),
        },
        tables: Tables {
            exp_body: TableMeta {
                size: exp.len(),
                bound: None,
                shift: 7,
            },
            exp_head: TableMeta {
                size: exp.len(),
                bound: None,
                shift: 7,
            },
            gelu: TableMeta {
                size: 2 * gelu_bound as usize,
                bound: Some(gelu_bound),
                shift: 0,
            },
        },
        layers,
        column_embeddings: IntTensor::new(vec![dims.groups, e], vec![0; dims.groups * e]),
        exp_body: exp.clone(),
        exp_head: exp,
        gelu: (-gelu_bound..gelu_bound).map(gelu).collect(),
        clamp_bits: clamp.clone(),
        hidden: None,
        taco: None,
    }
}

fn clamp_keys() -> Vec<String> {
    let mut keys: Vec<String> = LINEARS.iter().map(|s| format!("{s}:linear")).collect();
    keys.extend(
        [
            "attn:scores",
            "attn:attend",
            "res1:add",
            "ln:layernorm",
            "res2:add",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    keys
}

/// The scores changed before the softmax, for the tests of a forgery.
type Tweak<'a> = &'a dyn Fn(&mut IntTensor);

fn run(
    params: &Params,
    x0: &IntTensor,
    tweak: Tweak<'_>,
) -> Result<(Forward, BTreeMap<String, crate::model::SiteStats>)> {
    let mut sink = NullSink;
    let mut ops = Ops::new(params, &mut sink)?;
    let q = ops.linear("attn.q", x0)?;
    let k = ops.linear("attn.k", x0)?;
    let v = ops.linear("attn.v", x0)?;
    let mut scores = ops.scores("attn", &q, &k)?;
    tweak(&mut scores);
    let e = ops.softmax("attn", &scores)?;
    let y = ops.attend("attn", &e, &v)?;
    let x1 = ops.add("res1", x0, &y)?;
    let x2 = ops.layernorm("ln", &x1)?;
    let u = ops.linear("mlp.1", &x2)?;
    let gelu = ops.gelu("mlp", &u)?;
    let z = ops.linear("mlp.2", &gelu)?;
    let x3 = ops.add("res2", &x2, &z)?;
    let stats = ops.stats.clone();
    Ok((
        Forward {
            q,
            k,
            v,
            scores,
            e,
            y,
            x1,
            x2,
            u,
            gelu,
            z,
            x3,
        },
        stats,
    ))
}

/// The LayerNorm of one token as the model computes it, with its witnesses.
struct LnToken {
    mean: i64,
    mean_rem: i64,
    var: i64,
    var_rem: i64,
    s: i32,
    mantissa: i64,
    mantissa_rem: i64,
    rsqrt: i64,
}

fn ln_token(x: &[i64]) -> LnToken {
    let width = x.len() as i64;
    let total: i64 = x.iter().sum();
    let mean = floor_div(total, width);
    let squares: i64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let var = floor_div(squares, width) + EPS;
    let bits = 64 - var.leading_zeros() as i32;
    let mut s = bits - MANTISSA;
    s += s & 1;
    let mantissa = shift("ln", var, s);
    let (a, c) = ((-s).max(0), s.max(0));
    LnToken {
        mean,
        mean_rem: total - mean * width,
        var,
        var_rem: squares - (var - EPS) * width,
        s,
        mantissa,
        mantissa_rem: (var << a) - (mantissa << c),
        rsqrt: isqrt((1i64 << (2 * RSQRT)) / mantissa),
    }
}

impl Toy {
    /// Random parameters and input, the clamps calibrated in a first pass with
    /// clamps of 40 bits, and the second pass checked to clip nothing.
    pub fn new(dims: ToyDims) -> Result<Self> {
        let wide: BTreeMap<String, u32> = clamp_keys().into_iter().map(|k| (k, 40)).collect();
        let x0 = {
            let mut rng = SmallRng::seed_from_u64(dims.seed ^ 0x5eed);
            IntTensor::new(
                vec![dims.groups, dims.tokens, dims.lanes],
                (0..dims.num_tokens() * dims.lanes)
                    .map(|_| rng.random_range(-(1i64 << FRAC)..1 << FRAC))
                    .collect(),
            )
        };
        let first = params(
            &dims,
            &mut SmallRng::seed_from_u64(dims.seed),
            &wide,
            GELU_C,
        );
        let (_, stats) = run(&first, &x0, &|_| ())?;
        let clamp: BTreeMap<String, u32> = clamp_keys()
            .into_iter()
            .map(|k| {
                let bits = signed_bits(stats[&k].max_abs) + 1;
                (k, bits)
            })
            .collect();
        let gelu_bound = (1i64 << (clamp["mlp.1:linear"] - 1)).max(GELU_C);
        let params = params(
            &dims,
            &mut SmallRng::seed_from_u64(dims.seed),
            &clamp,
            gelu_bound,
        );
        let (_, stats) = run(&params, &x0, &|_| ())?;
        if let Some((k, _)) = stats.iter().find(|(_, s)| s.clips > 0) {
            return Err(GkrError::Witness(format!(
                "the calibrated clamp of {k} clips"
            )));
        }
        let variance = stats["ln:layernorm"].extra["variance_max"];
        let variance_bits = 64 - variance.leading_zeros() + 1;
        let s = variance_bits as i32 - MANTISSA;
        let s_max = (s + (s & 1)).max(S_MIN);
        Ok(Self {
            dims,
            params,
            x0,
            widths: Widths {
                clamp,
                variance_bits,
                s_max,
                gelu_bound,
            },
        })
    }

    /// The model's pass with the scores changed by `tweak` before the softmax: what a
    /// prover which forges the scores computes downstream of them.
    pub fn forward_with(&self, tweak: Tweak<'_>) -> Result<Forward> {
        Ok(run(&self.params, &self.x0, tweak)?.0)
    }

    pub fn forward(&self) -> Result<Forward> {
        self.forward_with(&|_| ())
    }

    fn layouts(&self) -> (Layout, Layout, Layout, Layout) {
        let d = &self.dims;
        let tok = Layout::new(&[("group", d.groups), ("token", d.tokens)]).unwrap();
        let x =
            Layout::new(&[("group", d.groups), ("token", d.tokens), ("lane", d.lanes)]).unwrap();
        let h = Layout::new(&[
            ("group", d.groups),
            ("token", d.tokens),
            ("hidden", d.hidden),
        ])
        .unwrap();
        let pair =
            Layout::new(&[("group", d.groups), ("token", d.tokens), ("key", d.tokens)]).unwrap();
        (tok, x, h, pair)
    }

    fn rows_of_pow(&self) -> usize {
        ((self.widths.s_max - S_MIN) / 2 + 1) as usize
    }

    /// The public tables: the exponential with its select column, GELU, the powers
    /// of two of the LayerNorm indexed by `s / 2`, and `[0, E)`.
    pub fn tables(&self) -> Result<Vec<Table<F>>> {
        let exp = &self.params.exp_body;
        let beyond: Vec<i64> = (0..exp.len())
            .map(|j| i64::from(j + 1 == exp.len()))
            .collect();
        let b = self.widths.gelu_bound;
        let rows = self.rows_of_pow();
        let s_of = |j: usize| S_MIN + 2 * j as i32;
        let pa: Vec<i64> = (0..rows).map(|j| 1i64 << (-s_of(j)).max(0)).collect();
        let pc: Vec<i64> = (0..rows).map(|j| 1i64 << s_of(j).max(0)).collect();
        let pf: Vec<i64> = (0..rows)
            .map(|j| 1i64 << ((self.widths.s_max - s_of(j)) / 2))
            .collect();
        Ok(vec![
            Table::new("exp", exp.len(), 0, &[("e", exp), ("beyond", &beyond)])?,
            Table::new("gelu", 2 * b as usize, -b, &[("y", &self.params.gelu)])?,
            Table::new(
                "lnpow",
                rows,
                (S_MIN / 2) as i64,
                &[("pa", &pa), ("pc", &pc), ("pf", &pf)],
            )?,
            Table::interval("lnrem", self.dims.lanes),
        ])
    }

    fn linear(
        &self,
        b: &mut Builder,
        site: &str,
        x: Id,
        (in_axis, n_in): (&str, usize),
        (out_axis, n_out): (&str, usize),
        check_quotient: bool,
    ) -> Result<Id> {
        let layer = &self.params.layers[site];
        b.scope("linear layers", site);
        let d = &self.dims;
        let w = b.param(
            &format!("{site}.w"),
            &Layout::new(&[("out", n_out), ("in", n_in)])?,
        )?;
        let bias = b.param(&format!("{site}.b"), &Layout::new(&[(out_axis, n_out)])?)?;
        let out = Layout::new(&[("group", d.groups), ("token", d.tokens), (out_axis, n_out)])?;
        let xn = b.name(x).to_string();
        let wn = b.name(w).to_string();
        let mm = b.matmul(
            &format!("{site}.mm"),
            (x, Operand::new(&xn, Some("group"), "token", in_axis)),
            (w, Operand::new(&wn, None, "out", "in")),
            &out,
            "activation",
        )?;
        let acc = b.linear(
            &format!("{site}.acc"),
            &out,
            vec![
                term(mm, F::ONE),
                term_masked(bias, F::ONE, &["group", "token"]),
            ],
            vec![],
            "activation",
        )?;
        let (q, _) = b.rescale(site, acc, layer.shift)?;
        if check_quotient {
            b.range_check(q, layer.clamp_bits, true)?;
        }
        Ok(q)
    }

    /// The graph of the toy under a commit policy, in limbs of `limb_bits` bits.
    pub fn graph(&self, policy: CommitPolicy, limb_bits: u32, grouping: Grouping) -> Result<Graph> {
        let d = self.dims;
        let wd = &self.widths;
        let (tok, lx, lh, pair) = self.layouts();
        let k_bits = d.exp_bits;
        let mut b = Builder::new(policy, limb_bits);
        for t in self.tables()? {
            b.table(t)?;
        }
        b.scope("proof: input", "x0");
        let x0 = b.input("x0", &lx)?;

        // The attention: scores without rescale, the exponential with its 7-bit
        // remainder and the select of the pairs beyond the table, the maximum, the
        // row sums, the weighted sum of the raw exponentials and the division.
        let lane = ("lane", d.lanes);
        let q = self.linear(&mut b, "attn.q", x0, lane, lane, true)?;
        let k = self.linear(&mut b, "attn.k", x0, lane, lane, true)?;
        let v = self.linear(&mut b, "attn.v", x0, lane, lane, true)?;
        b.scope("attention products", "attn.scores");
        let scores = b.matmul(
            "attn.scores",
            (q, Operand::new("attn.q", Some("group"), "token", "lane")),
            (k, Operand::new("attn.k", Some("group"), "token", "lane")),
            &pair,
            "scores",
        )?;
        b.scope("softmax", "attn.softmax");
        let max = b.advice("attn.max", &tok)?;
        // `d = mask_key · m − s`, which is `mask_key · (m − s)` since the scores vanish
        // on the padded keys, the keys being zero there.
        let diff = b.linear(
            "attn.d",
            &pair,
            vec![term_masked(max, F::ONE, &["key"]), term(scores, F::NEG_ONE)],
            vec![],
            "activation",
        )?;
        let rho = b.advice("attn.exp.rem", &pair)?;
        b.range_check(rho, 7, false)?;
        let inv = pow2(7).inverse();
        let h = b.combine("attn.h", &[(diff, inv), (rho, -inv)], "activation")?;
        let sigma = b.advice("attn.beyond", &pair)?;
        let sh = b.hadamard("attn.beyond.h", sigma, h, "activation")?;
        let index = b.combine(
            "attn.index",
            &[(h, F::ONE), (sh, F::NEG_ONE), (sigma, pow2(k_bits))],
            "activation",
        )?;
        let e = b.advice("attn.e", &pair)?;
        b.lookup(
            "attn.exp",
            "exp",
            &[(index, F::ONE), (e, F::ONE), (sigma, F::ONE)],
        )?;
        let over = b.combine(
            "attn.over",
            &[(sh, F::ONE), (sigma, -pow2(k_bits))],
            "activation",
        )?;
        let score_bits = wd.clamp["attn:scores"];
        b.range_check(over, score_bits.saturating_sub(7).max(1), false)?;
        let leaves = b.linear(
            "attn.leaves",
            &pair,
            vec![term(diff, F::ONE)],
            vec![(F::NEG_ONE, vec!["key".into()]), (F::ONE, vec![])],
            "activation",
        )?;
        b.product_zero("attn.max", leaves, "key")?;
        let sum = b.sum("attn.sum", e, "key", "activation")?;
        b.scope("attention products", "attn.out");
        let out = b.matmul(
            "attn.out",
            (e, Operand::new("attn.e", Some("group"), "token", "key")),
            (v, Operand::new("attn.v", Some("group"), "lane", "token")),
            &lx,
            "activation",
        )?;
        let y = b.advice("attn.y", &lx)?;
        let ys = b.hadamard("attn.y.sum", y, sum, "activation")?;
        let div_rem = b.advice("attn.div.rem", &lx)?;
        b.zero_check(
            "attn.div",
            &[(out, F::ONE), (ys, F::NEG_ONE), (div_rem, F::NEG_ONE)],
        )?;
        let sum_bits = 17 + (usize::BITS - (d.tokens - 1).leading_zeros());
        b.range_check(div_rem, sum_bits, false)?;
        let gap = b.linear(
            "attn.div.gap",
            &lx,
            vec![
                term_masked(sum, F::ONE, &["lane"]),
                term(div_rem, F::NEG_ONE),
            ],
            vec![(
                F::NEG_ONE,
                vec!["group".into(), "token".into(), "lane".into()],
            )],
            "activation",
        )?;
        b.range_check(gap, sum_bits, false)?;
        b.range_check(y, wd.clamp["attn:attend"], true)?;
        b.scope("residual additions", "res1");
        let x1 = b.combine("res1", &[(x0, F::ONE), (y, F::ONE)], "stream")?;

        // The LayerNorm of Section 5 as amended: the mean and the variance with their
        // remainders, the variance range-checked, the mantissa and its remainder
        // checked directly, the even exponent looked up at s / 2, the reciprocal square
        // root by two differences, and the output rescaled by a fixed shift.
        b.scope("LayerNorm", "ln");
        let width = F::from_u64(d.lanes as u64);
        let tok_axes = vec!["group".to_string(), "token".to_string()];
        let xs = b.sum("ln.sum", x1, "lane", "activation")?;
        let mean = b.advice("ln.mean", &tok)?;
        let mean_rem = b.advice("ln.mean.rem", &tok)?;
        b.zero_check(
            "ln.mean",
            &[(xs, F::ONE), (mean, -width), (mean_rem, F::NEG_ONE)],
        )?;
        b.range_lookup("ln.mean.rem:range", "lnrem", mean_rem)?;
        b.range_check(mean, wd.clamp["res1:add"], true)?;
        // `c = x1 − mask_lane · μ`, which is `mask_lane · (x1 − μ)` since the stream
        // vanishes on the padded lanes.
        let c = b.linear(
            "ln.centred",
            &lx,
            vec![term(x1, F::ONE), term_masked(mean, F::NEG_ONE, &["lane"])],
            vec![],
            "activation",
        )?;
        let c2 = b.hadamard("ln.square", c, c, "activation")?;
        let squares = b.sum("ln.squares", c2, "lane", "activation")?;
        let var = b.advice("ln.var", &tok)?;
        let var_rem = b.advice("ln.var.rem", &tok)?;
        let tok_mask = b.mask(&tok)?;
        b.zero_check(
            "ln.var",
            &[
                (squares, F::ONE),
                (var, -width),
                (var_rem, F::NEG_ONE),
                (tok_mask, width * F::from_u64(EPS as u64)),
            ],
        )?;
        b.range_lookup("ln.var.rem:range", "lnrem", var_rem)?;
        b.range_check(var, wd.variance_bits, false)?;
        let s = b.advice("ln.exp", &tok)?;
        let pa = b.advice("ln.pow.a", &tok)?;
        let pc = b.advice("ln.pow.c", &tok)?;
        let pf = b.advice("ln.pow.f", &tok)?;
        b.lookup(
            "ln.pow",
            "lnpow",
            &[
                (s, F::TWO.inverse()),
                (pa, F::ONE),
                (pc, F::ONE),
                (pf, F::ONE),
            ],
        )?;
        let m = b.advice("ln.mantissa", &tok)?;
        let m_rem = b.advice("ln.mantissa.rem", &tok)?;
        let vpa = b.hadamard("ln.var.shifted", var, pa, "activation")?;
        let mpc = b.hadamard("ln.mantissa.shifted", m, pc, "activation")?;
        b.zero_check(
            "ln.mantissa",
            &[(vpa, F::ONE), (mpc, F::NEG_ONE), (m_rem, F::NEG_ONE)],
        )?;
        let rem_bits = wd.s_max.max(1) as u32;
        b.range_check(m_rem, rem_bits, false)?;
        let m_gap = b.linear(
            "ln.mantissa.gap",
            &tok,
            vec![term(pc, F::ONE), term(m_rem, F::NEG_ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_gap, rem_bits, false)?;
        let lo = MANTISSA as u32 - 2;
        let m_low = b.linear(
            "ln.mantissa.low",
            &tok,
            vec![term(m, F::ONE)],
            vec![(-pow2(lo), tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_low, MANTISSA as u32, false)?;
        let m_high = b.linear(
            "ln.mantissa.high",
            &tok,
            vec![term(m, F::NEG_ONE)],
            vec![(pow2(MANTISSA as u32) - F::ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_high, MANTISSA as u32, false)?;
        let r = b.advice("ln.rsqrt", &tok)?;
        let r_low = b.linear(
            "ln.rsqrt.low",
            &tok,
            vec![term(r, F::ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(r_low, 20, false)?;
        let rr = b.hadamard("ln.rsqrt.sq", r, r, "activation")?;
        let rrm = b.hadamard("ln.rsqrt.sqm", rr, m, "activation")?;
        let rm = b.hadamard("ln.rsqrt.m", r, m, "activation")?;
        let diff_a = b.linear(
            "ln.rsqrt.a",
            &tok,
            vec![term(rrm, F::NEG_ONE)],
            vec![(pow2(2 * RSQRT as u32), tok_axes.clone())],
            "activation",
        )?;
        b.range_check(diff_a, 46, false)?;
        let diff_b = b.linear(
            "ln.rsqrt.b",
            &tok,
            vec![term(rm, F::TWO), term(m, F::ONE), term(diff_a, F::NEG_ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(diff_b, 46, false)?;
        let cr = b.hadamard("ln.prod", c, r, "activation")?;
        let crf = b.hadamard("ln.prod.scaled", cr, pf, "activation")?;
        let out_shift = (RSQRT + wd.s_max / 2 - FRAC as i32) as u32;
        let (x2, _) = b.rescale("ln", crf, out_shift)?;
        b.range_check(x2, wd.clamp["ln:layernorm"], true)?;

        // The MLP: the GELU lookup bounds the first quotient, which needs no check.
        let u = self.linear(&mut b, "mlp.1", x2, lane, ("hidden", d.hidden), false)?;
        b.scope("GELU", "mlp.gelu");
        let g = b.advice("mlp.gelu", &lh)?;
        b.lookup("mlp.gelu", "gelu", &[(u, F::ONE), (g, F::ONE)])?;
        let z = self.linear(&mut b, "mlp.2", g, ("hidden", d.hidden), lane, true)?;
        b.scope("residual additions", "res2");
        let x3 = b.combine("res2", &[(x2, F::ONE), (z, F::ONE)], "stream")?;
        b.output(x3);
        b.finish(grouping)
    }

    /// The committed tensors the model gives: the input, the parameters, and the
    /// advice of every site under the policy, without the limbs and multiplicities,
    /// which `complete` derives.
    pub fn witness(&self, policy: &CommitPolicy) -> Result<Witness> {
        self.witness_from(policy, &self.forward()?)
    }

    /// The same from a pass of the model, e.g. one with forged scores.
    pub fn witness_from(&self, policy: &CommitPolicy, fw: &Forward) -> Result<Witness> {
        let d = self.dims;
        let mut w = Witness::default();
        let put = |w: &mut Witness, name: &str, axes: &[&str], t: &IntTensor| -> Result<()> {
            w.insert(name, Tensor::<F>::from_int(axes, t)?);
            Ok(())
        };
        let x_axes = ["group", "token", "lane"];
        let tok_axes = ["group", "token"];
        let pair_axes = ["group", "token", "key"];
        put(&mut w, "x0", &x_axes, &self.x0)?;
        let inputs = [
            ("attn.q", &self.x0, &fw.q, "lane"),
            ("attn.k", &self.x0, &fw.k, "lane"),
            ("attn.v", &self.x0, &fw.v, "lane"),
            ("mlp.1", &fw.x2, &fw.u, "hidden"),
            ("mlp.2", &fw.gelu, &fw.z, "lane"),
        ];
        for (site, x, q, out_axis) in inputs {
            let layer = &self.params.layers[site];
            put(&mut w, &format!("{site}.w"), &["out", "in"], &layer.weight)?;
            let bias = layer.bias.as_ref().unwrap();
            put(&mut w, &format!("{site}.b"), &[out_axis], bias)?;
            let (n_out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
            let rows = x.len() / n_in;
            let mut rem = vec![0i64; rows * n_out];
            for row in 0..rows {
                for o in 0..n_out {
                    let acc: i64 = (0..n_in)
                        .map(|i| x.data[row * n_in + i] * layer.weight.data[o * n_in + i])
                        .sum::<i64>()
                        + bias.data[o];
                    let quotient = acc >> layer.shift;
                    if quotient != q.data[row * n_out + o] {
                        return Err(GkrError::Witness(format!(
                            "{site}: the model's quotient differs"
                        )));
                    }
                    rem[row * n_out + o] = acc - (quotient << layer.shift);
                }
            }
            let shape = vec![d.groups, d.tokens, n_out];
            put(
                &mut w,
                &format!("{site}.rem"),
                &["group", "token", out_axis],
                &IntTensor::new(shape, rem),
            )?;
            if policy.quotients {
                put(&mut w, site, &["group", "token", out_axis], q)?;
            }
        }

        // The attention advice.
        let (n, e_lanes) = (d.tokens, d.lanes);
        let size = (1i64) << d.exp_bits;
        let mut max = vec![0i64; d.groups * n];
        let mut rho = vec![0i64; d.pairs()];
        let mut sigma = vec![0i64; d.pairs()];
        for row in 0..d.groups * n {
            let s = &fw.scores.data[row * n..(row + 1) * n];
            let m = *s.iter().max().unwrap();
            max[row] = m;
            for (j, &sj) in s.iter().enumerate() {
                let diff = m - sj;
                rho[row * n + j] = diff & 127;
                sigma[row * n + j] = i64::from((diff >> 7) >= size);
            }
        }
        put(
            &mut w,
            "attn.max",
            &tok_axes,
            &IntTensor::new(vec![d.groups, n], max),
        )?;
        let pair_shape = vec![d.groups, n, n];
        put(
            &mut w,
            "attn.exp.rem",
            &pair_axes,
            &IntTensor::new(pair_shape.clone(), rho),
        )?;
        put(
            &mut w,
            "attn.beyond",
            &pair_axes,
            &IntTensor::new(pair_shape, sigma),
        )?;
        put(&mut w, "attn.e", &pair_axes, &fw.e)?;
        put(&mut w, "attn.y", &x_axes, &fw.y)?;
        let mut div_rem = vec![0i64; d.num_tokens() * e_lanes];
        for row in 0..d.groups * n {
            let (g, t) = (row / n, row % n);
            let e_row = &fw.e.data[row * n..(row + 1) * n];
            let sum: i64 = e_row.iter().sum();
            for l in 0..e_lanes {
                let o: i64 = (0..n)
                    .map(|j| e_row[j] * fw.v.data[(g * n + j) * e_lanes + l])
                    .sum();
                let y = fw.y.data[row * e_lanes + l];
                let r = o - y * sum;
                if !(0..sum).contains(&r) {
                    return Err(GkrError::Witness(format!(
                        "attn: the division of ({g}, {t}, {l}) differs"
                    )));
                }
                div_rem[row * e_lanes + l] = r;
            }
        }
        let x_shape = vec![d.groups, n, e_lanes];
        put(
            &mut w,
            "attn.div.rem",
            &x_axes,
            &IntTensor::new(x_shape.clone(), div_rem),
        )?;

        // The LayerNorm witnesses.
        let tokens = d.num_tokens();
        let mut cols: BTreeMap<&str, Vec<i64>> = BTreeMap::new();
        let mut out_rem = vec![0i64; tokens * e_lanes];
        let s_max = self.widths.s_max;
        let out_shift = RSQRT + s_max / 2 - FRAC as i32;
        for tkn in 0..tokens {
            let x = &fw.x1.data[tkn * e_lanes..(tkn + 1) * e_lanes];
            let ln = ln_token(x);
            let (a, c) = ((-ln.s).max(0), ln.s.max(0));
            for (name, v) in [
                ("ln.mean", ln.mean),
                ("ln.mean.rem", ln.mean_rem),
                ("ln.var", ln.var),
                ("ln.var.rem", ln.var_rem),
                ("ln.exp", ln.s as i64),
                ("ln.pow.a", 1i64 << a),
                ("ln.pow.c", 1i64 << c),
                ("ln.pow.f", 1i64 << ((s_max - ln.s) / 2)),
                ("ln.mantissa", ln.mantissa),
                ("ln.mantissa.rem", ln.mantissa_rem),
                ("ln.rsqrt", ln.rsqrt),
            ] {
                cols.entry(name).or_default().push(v);
            }
            if ln.s > s_max {
                return Err(GkrError::Witness(format!(
                    "ln: exponent {} above {s_max}",
                    ln.s
                )));
            }
            for l in 0..e_lanes {
                let product = (x[l] - ln.mean) * ln.rsqrt * (1i64 << ((s_max - ln.s) / 2));
                let y = product >> out_shift;
                if y != fw.x2.data[tkn * e_lanes + l] {
                    return Err(GkrError::Witness(format!(
                        "ln: the output of token {tkn} differs"
                    )));
                }
                out_rem[tkn * e_lanes + l] = product - (y << out_shift);
            }
        }
        for (name, v) in cols {
            put(
                &mut w,
                name,
                &tok_axes,
                &IntTensor::new(vec![d.groups, n], v),
            )?;
        }
        put(&mut w, "ln.rem", &x_axes, &IntTensor::new(x_shape, out_rem))?;
        if policy.quotients {
            put(&mut w, "ln", &x_axes, &fw.x2)?;
        }
        put(&mut w, "mlp.gelu", &["group", "token", "hidden"], &fw.gelu)?;
        Ok(w)
    }

    /// The model's output on the toy, as the graph's output tensor.
    pub fn output(&self) -> Result<Tensor<F>> {
        Ok(Tensor::<F>::from_int(
            &["group", "token", "lane"],
            &self.forward()?.x3,
        )?)
    }

    /// How many pairs fall beyond the exponential table.
    pub fn pairs_beyond(&self) -> Result<usize> {
        let fw = self.forward()?;
        let n = self.dims.tokens;
        let size = 1i64 << self.dims.exp_bits;
        Ok((0..self.dims.groups * n)
            .map(|row| {
                let s = &fw.scores.data[row * n..(row + 1) * n];
                let m = *s.iter().max().unwrap();
                s.iter().filter(|&&v| (m - v) >> 7 >= size).count()
            })
            .sum())
    }
}
