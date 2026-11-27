//! The relations of Section 5 of the plan as amended at M3 and M4, which the graph of
//! a query and the graphs of phase A share: the linear layer with its rescale, the
//! deferred attention of v2 (scores, softmax and division), the LayerNorm, and the
//! head split of the stream.
//!
//! A relation is written over named axes, whatever the tokens are: the `(column,
//! lane)` stream of a query, or the `(row, column, lane)` stream of the training rows,
//! whose linear layers take the training rows as the instance axis of their matrix
//! product and the columns as its free axis. The node names are those of the sites of
//! the model, so that a graph's advice is named after the trace it comes from.

use p3_field::{Field, PrimeCharacteristicRing};

use super::setup::{
    EXP_WIDE, EXP_WIDE_MAX, S_MAX, VARIANCE_BITS, clip_table, exp_table, exp_wide_table,
    gelu_table, lnpow_table, lnrem_table,
};
use super::{Result, TabpfnError};
use crate::gkr::graph::{pow2, term, term_masked};
use crate::gkr::{Builder, CommitPolicy, Id, WideExp};
use crate::model::Params;
use crate::poly::{F, Layout};
use crate::sumcheck::matmul::Operand;

/// The exponential's index has 16 bits. Its remainder has the shift of the table,
/// 7 bits in TabPFN v2 and the predictor of TACO, whose scores have 16 fractional
/// bits, and 11 in the compressor of TACO, whose queries and keys have 10 fractional
/// bits and its scores 20 (`t0.md`, Decision 9).
pub(super) const EXP_BITS: u32 = 16;

/// How the bias of a linear layer enters its accumulator.
pub(super) enum Bias {
    None,
    /// Repeated over the real tokens.
    Tokens,
    /// At the column of a public one-hot only.
    Row(Id),
}

/// The token axes of a linear layer: the instance axis of its product, if any, and
/// the free axis of its input with the name the output gives it.
#[derive(Clone, Copy)]
pub(super) struct Tokens<'s> {
    pub inst: Option<&'s str>,
    pub free: &'s str,
    pub out: &'s str,
}

impl<'s> Tokens<'s> {
    /// Tokens on one axis, renamed or not.
    pub fn on(free: &'s str, out: &'s str) -> Self {
        Self {
            inst: None,
            free,
            out,
        }
    }

    /// Tokens on an instance axis and a free axis, renamed or not.
    pub fn batched(inst: &'s str, free: &'s str, out: &'s str) -> Self {
        Self {
            inst: Some(inst),
            free,
            out,
        }
    }
}

/// The axes of one attention: the instance axis which leads both operands, the rows
/// of the queries and the keys.
#[derive(Clone, Copy)]
pub(super) struct Heads<'s> {
    pub inst: &'s str,
    pub rows: &'s str,
    pub keys: &'s str,
}

pub(super) struct Arith<'a> {
    pub params: &'a Params,
    pub b: Builder,
    /// The shift of the exponential's index, `params.tables.exp_body.shift`.
    exp_shift: u32,
    /// The wide tables of the exponential, when the policy has them.
    wide_exp: Option<WideExp>,
}

/// The bits of the differences `max − s` of a softmax on scores of `score_bits` bits:
/// one less than the width of the scores. The width `b` of a score site is at least
/// the worst case of its queries and keys (`bounds::worst_case`), whose magnitude is
/// at most `2^(b − 2)` (`model::widths`). Only products of the lower ends of two
/// clamps reach that magnitude, and they are positive: a score is in
/// `(−2^(b − 2), 2^(b − 2)]` and a difference below `2^(b − 1)`.
pub(super) fn difference_bits(score_bits: u32) -> u32 {
    score_bits.saturating_sub(1)
}

/// The bits of the wide table in which a softmax of `pairs` real pairs whose
/// differences have `diff_bits` bits looks its exponential up, if the policy makes
/// the site wide: the bits of its indices `h < 2^(diff_bits − shift)`, under the shift
/// `shift` of the exponential's index (`params.tables.exp_body.shift`), at least
/// those of a table which holds the exponentials and one zero.
pub(super) fn wide_site(
    wide_exp: Option<WideExp>,
    diff_bits: u32,
    shift: u32,
    pairs: usize,
) -> Option<u32> {
    let bits = diff_bits.saturating_sub(shift).max(EXP_BITS + 1);
    wide_exp
        .is_some_and(|w| bits <= EXP_WIDE_MAX && w.holds(bits, pairs))
        .then_some(bits)
}

impl<'a> Arith<'a> {
    /// A builder for the graphs of the v2 model, with its tables: the exponential and
    /// GELU committed with the parameters, when the graph has an attention and an MLP,
    /// and the powers of two, `[0, E)` and the clamp's selectors public.
    pub fn new(
        params: &'a Params,
        policy: CommitPolicy,
        limb_bits: u32,
        (exp, gelu): (bool, bool),
    ) -> Result<Self> {
        // The formats of v2: queries and keys of their own format, 8 fractional bits
        // in TabPFN v2 and 10 in the compressor of TACO, scores with no rescale, and
        // the deferred division.
        let f = &params.formats;
        if !f.deferred_division
            || !matches!(f.qk_frac_bits, Some(8 | 10))
            || f.score_shift != 0
            || f.score_frac_bits != 2 * f.qk_frac_bits.unwrap_or(0)
        {
            return Err(TabpfnError::Statement(format!(
                "the graphs prove v2, not {}",
                params.config_name
            )));
        }
        let exp_shift = params.tables.exp_body.shift;
        if f.stream_frac_bits != f.attn_out_frac_bits
            || !(1..f.score_frac_bits).contains(&exp_shift)
        {
            return Err(TabpfnError::Statement(
                "the division and the exponential index of v2 as exported".into(),
            ));
        }
        // The index has 16 bits, and the width of the row sums in the division
        // assumes exponentials of at most 2^16, i.e. 16 fractional bits.
        if params.tables.exp_body.size != 1 << EXP_BITS
            || params.formats.exp_out_frac_bits != 16
            || params.exp_body.iter().any(|&e| !(0..=1 << 16).contains(&e))
        {
            return Err(TabpfnError::Statement(format!(
                "an exponential table of {} entries in [0, 2^16] expected",
                1 << EXP_BITS
            )));
        }
        if params.arch.H * params.arch.D != params.arch.E {
            return Err(TabpfnError::Statement(
                "heads do not split the lanes".into(),
            ));
        }
        // The widths of the parameters must bound every rescale below the field, its
        // quotient as far as the proven clamp reaches.
        super::bounds::bounds(params)?;
        let wide_exp = policy.wide_exp;
        let mut b = Builder::new(policy, limb_bits);
        b.scope("proof: tables", "tables");
        // Under wide tables, the table of the exponentials is registered by the
        // first site which is not wide (`softmax`), since a graph may have none.
        if exp && wide_exp.is_none() {
            b.committed_table(exp_table(params)?)?;
        }
        if gelu {
            b.committed_table(gelu_table(params)?)?;
        }
        b.table(lnpow_table()?)?;
        b.table(lnrem_table(params))?;
        b.table(clip_table()?)?;
        Ok(Self {
            params,
            b,
            exp_shift,
            wide_exp,
        })
    }

    /// The clamp of the integer `x` to the signed range `[L, H]` of `bits` bits,
    /// proven rather than assumed (DeepProve, Appendix C). `x` is split as
    /// `2^(bits − 1) · u + v`, with `v` range-checked to `bits − 1` bits and `u`
    /// committed; `(u, hi, lo)` is looked up in the table `clip`, so that `u` is an
    /// integer of `CLIP_BITS` signed bits and `hi = [u ≥ 1]`, `lo = [u ≤ −2]` are its
    /// committed selectors. `x` is then an integer, within the range exactly when
    /// `u ∈ {−1, 0}`, above `H` when `hi` is set and below `L` when `lo` is, and the
    /// output `y = x − (hi + lo) · x + H · hi + L · lo` is `clamp(x)`, within the range
    /// by construction, with no choice left to the prover. The model clamps every such
    /// site, and a range check of `x` alone leaves a row on which it clips without a
    /// witness. Returns `y`.
    pub fn saturate(&mut self, name: &str, x: Id, bits: u32) -> Result<Id> {
        let layout = self.b.layout_of(x).clone();
        let half = pow2(bits - 1);
        let u = self.b.advice(&format!("{name}.clip.u"), &layout)?;
        let v = self.b.combine(
            &format!("{name}.clip.v"),
            &[(x, F::ONE), (u, -half)],
            "activation",
        )?;
        self.b.range_check(v, bits - 1, false)?;
        let hi = self.b.advice(&format!("{name}.clip.hi"), &layout)?;
        let lo = self.b.advice(&format!("{name}.clip.lo"), &layout)?;
        self.b.lookup(
            &format!("{name}.clip"),
            "clip",
            &[(u, F::ONE), (hi, F::ONE), (lo, F::ONE)],
        )?;
        let t = self.b.combine(
            &format!("{name}.clip.t"),
            &[(hi, F::ONE), (lo, F::ONE)],
            "activation",
        )?;
        let tx = self
            .b
            .hadamard(&format!("{name}.clip.tx"), t, x, "activation")?;
        // H = 2^(bits − 1) − 1 and L = −2^(bits − 1).
        Ok(self.b.combine(
            &format!("{name}.clamped"),
            &[
                (x, F::ONE),
                (tx, F::NEG_ONE),
                (hi, half - F::ONE),
                (lo, -half),
            ],
            "activation",
        )?)
    }

    pub fn clamp(&self, key: &str) -> Result<u32> {
        self.params
            .clamp_bits
            .get(key)
            .copied()
            .ok_or_else(|| TabpfnError::Statement(format!("no clamp width for {key}")))
    }

    pub fn layout(axes: &[(&str, usize)]) -> Result<Layout> {
        Ok(Layout::new(axes)?)
    }

    /// `clamp(⌊(x · Wᵀ + B) / 2^s⌋)` on the tokens of `x`, with the remainder
    /// range-checked and the clamp of the site proven (`saturate`), as the model
    /// clamps every linear layer, a GELU's input included.
    pub fn linear(
        &mut self,
        site: &str,
        x: Id,
        tok: Tokens,
        in_axis: &str,
        out_axis: &str,
        bias: Bias,
    ) -> Result<Id> {
        let layer = self
            .params
            .layers
            .get(site)
            .ok_or_else(|| TabpfnError::Statement(format!("no layer {site}")))?;
        let (n_out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
        let lx = self.b.layout_of(x).clone();
        let tokens = lx.axis(tok.free)?.size;
        let mut axes = Vec::with_capacity(3);
        if let Some(i) = tok.inst {
            axes.push((i, lx.axis(i)?.size));
        }
        axes.push((tok.out, tokens));
        axes.push((out_axis, n_out));
        let out = Self::layout(&axes)?;
        let token_axes: Vec<&str> = tok.inst.into_iter().chain([tok.out]).collect();
        self.b.scope("linear layers", site);
        let w = self.b.param(
            &format!("{site}.w"),
            &Self::layout(&[("out", n_out), ("in", n_in)])?,
        )?;
        let xn = self.b.name(x).to_string();
        let wn = self.b.name(w).to_string();
        let mm = self.b.matmul(
            &format!("{site}.mm"),
            (x, Operand::new(&xn, tok.inst, tok.free, in_axis)),
            (w, Operand::new(&wn, None, "out", "in")),
            &out,
            "activation",
        )?;
        let acc = match bias {
            Bias::None if layer.bias.is_some() => {
                return Err(TabpfnError::Statement(format!(
                    "{site} has a bias the graph does not add"
                )));
            }
            Bias::None => mm,
            _ if layer.bias.is_none() => {
                return Err(TabpfnError::Statement(format!("{site} has no bias")));
            }
            Bias::Tokens => {
                let bias = self
                    .b
                    .param(&format!("{site}.b"), &Self::layout(&[(out_axis, n_out)])?)?;
                self.b.linear(
                    &format!("{site}.acc"),
                    &out,
                    vec![term(mm, F::ONE), term_masked(bias, F::ONE, &token_axes)],
                    vec![],
                    "activation",
                )?
            }
            Bias::Row(onehot) => {
                let bias = self
                    .b
                    .param(&format!("{site}.b"), &Self::layout(&[(out_axis, n_out)])?)?;
                let spread = self.b.linear(
                    &format!("{site}.b.spread"),
                    &out,
                    vec![term_masked(bias, F::ONE, &token_axes)],
                    vec![],
                    "activation",
                )?;
                let at = self
                    .b
                    .hadamard(&format!("{site}.b.row"), spread, onehot, "activation")?;
                self.b.combine(
                    &format!("{site}.acc"),
                    &[(mm, F::ONE), (at, F::ONE)],
                    "activation",
                )?
            }
        };
        let (q, _) = self.b.rescale(site, acc, layer.shift)?;
        self.saturate(site, q, layer.clamp_bits)
    }

    /// The softmax of v2 on `scores` over the axis `key`, rows `rows`: the committed
    /// maximum and its product tree, the exponential remainder of the table's shift
    /// `s`, the select of the pairs beyond the table, the lookup of `(ι, e, σ)` and
    /// the row sums. Returns the exponentials and their sums.
    ///
    /// At a wide site (`CommitPolicy::wide_exp`, `wide_site`) the select `σ`, its
    /// product with the index and the range check of the pairs beyond the table are
    /// replaced by one lookup of `(h, e)` in a table of the exponential over every
    /// index of the site, 0 from `2^16` on. A pair then commits `ρ` and `e` and makes
    /// two lookups, where the select commits `ρ`, `σ`, `e` and one or two limbs and
    /// makes three or four. The relation proven is the same: `d = 2^s h + ρ ≥ 0` with
    /// `ρ` in `[0, 2^s)`, and `e = T[min(h, 2^16)]`.
    ///
    /// The scores have no clamp here. `diff_bits` bounds the differences `d` for
    /// every input (`difference_bits`), so that the index of every pair is in its
    /// wide table, or the part of it beyond the table within its range check.
    pub fn softmax(
        &mut self,
        site: &str,
        scores: Id,
        rows: &Layout,
        key: &str,
        diff_bits: u32,
    ) -> Result<(Id, Id)> {
        let pair = self.b.layout_of(scores).clone();
        self.b.scope("softmax", site);
        let max = self.b.advice(&format!("{site}.max"), rows)?;
        // `d = mask_key · m − s`, which is `mask_key · (m − s)` since the scores
        // vanish on the padded keys.
        let diff = self.b.linear(
            &format!("{site}.d"),
            &pair,
            vec![term_masked(max, F::ONE, &[key]), term(scores, F::NEG_ONE)],
            vec![],
            "activation",
        )?;
        let rho = self.b.advice(&format!("{site}.exp.rem"), &pair)?;
        self.b.range_check(rho, self.exp_shift, false)?;
        let inv = pow2(self.exp_shift).inverse();
        let h = self.b.combine(
            &format!("{site}.h"),
            &[(diff, inv), (rho, -inv)],
            "activation",
        )?;
        // Under a wide table, which holds every index of the site, one lookup of
        // `(h, e)` gives the exponential, 0 from `2^16` on, and `h ≥ 0`.
        let pairs: usize = pair.real_sizes().iter().product();
        if let Some(bits) = wide_site(self.wide_exp, diff_bits, self.exp_shift, pairs) {
            let table = format!("{EXP_WIDE}{bits}");
            if self.b.table_named(&table).is_none() {
                self.b.table(exp_wide_table(self.params, bits)?)?;
            }
            let e = self.b.advice(&format!("{site}.e"), &pair)?;
            self.b
                .lookup(&format!("{site}.exp"), &table, &[(h, F::ONE), (e, F::ONE)])?;
            let leaves = self.b.linear(
                &format!("{site}.leaves"),
                &pair,
                vec![term(diff, F::ONE)],
                vec![(F::NEG_ONE, vec![key.to_string()]), (F::ONE, vec![])],
                "activation",
            )?;
            self.b.product_zero(&format!("{site}.max"), leaves, key)?;
            let sum = self.b.sum(&format!("{site}.sum"), e, key, "activation")?;
            return Ok((e, sum));
        }
        if self.wide_exp.is_some() {
            self.b.committed_table(exp_table(self.params)?)?;
        }
        let sigma = self.b.advice(&format!("{site}.beyond"), &pair)?;
        let sh = self
            .b
            .hadamard(&format!("{site}.beyond.h"), sigma, h, "activation")?;
        let index = self.b.combine(
            &format!("{site}.index"),
            &[(h, F::ONE), (sh, F::NEG_ONE), (sigma, pow2(EXP_BITS))],
            "activation",
        )?;
        let e = self.b.advice(&format!("{site}.e"), &pair)?;
        self.b.lookup(
            &format!("{site}.exp"),
            "exp",
            &[(index, F::ONE), (e, F::ONE), (sigma, F::ONE)],
        )?;
        let over = self.b.combine(
            &format!("{site}.over"),
            &[(sh, F::ONE), (sigma, -pow2(EXP_BITS))],
            "activation",
        )?;
        self.b
            .range_check(over, diff_bits.saturating_sub(self.exp_shift).max(1), false)?;
        let leaves = self.b.linear(
            &format!("{site}.leaves"),
            &pair,
            vec![term(diff, F::ONE)],
            vec![(F::NEG_ONE, vec![key.to_string()]), (F::ONE, vec![])],
            "activation",
        )?;
        self.b.product_zero(&format!("{site}.max"), leaves, key)?;
        let sum = self.b.sum(&format!("{site}.sum"), e, key, "activation")?;
        Ok((e, sum))
    }

    /// The deferred division of v2 per output: `O = y · S + ρ` with `ρ` and
    /// `S − 1 − ρ` range-checked to the width of the row sums, and the clamp of the
    /// attention output proven on `y` (`saturate`), which an average of the values
    /// bounds. Returns the clamped `y`.
    pub fn division(
        &mut self,
        site: &str,
        out: Id,
        sum: Id,
        lane: &str,
        keys: usize,
        clamp: u32,
    ) -> Result<Id> {
        let lo = self.b.layout_of(out).clone();
        // `qtab.cost` books the division per output with the attention products.
        self.b.scope("attention products", &format!("{site}.div"));
        let y = self.b.advice(&format!("{site}.y"), &lo)?;
        let ys = self
            .b
            .hadamard(&format!("{site}.y.sum"), y, sum, "activation")?;
        let rem = self.b.advice(&format!("{site}.div.rem"), &lo)?;
        self.b.zero_check(
            &format!("{site}.div"),
            &[(out, F::ONE), (ys, F::NEG_ONE), (rem, F::NEG_ONE)],
        )?;
        // The row sum is at most `keys · 2^16`.
        let sum_bits = 17 + (usize::BITS - (keys.max(2) - 1).leading_zeros());
        self.b.range_check(rem, sum_bits, false)?;
        let all: Vec<String> = lo.axes().iter().map(|a| a.name.clone()).collect();
        let gap = self.b.linear(
            &format!("{site}.div.gap"),
            &lo,
            vec![term_masked(sum, F::ONE, &[lane]), term(rem, F::NEG_ONE)],
            vec![(F::NEG_ONE, all)],
            "activation",
        )?;
        self.b.range_check(gap, sum_bits, false)?;
        self.saturate(&format!("{site}.y"), y, clamp)
    }

    /// One attention of v2 under the sites `site` and the clamps of `clamps`: the
    /// scores of the queries `(inst, rows, dim)` and the keys `(inst, keys, dim)`,
    /// batched over the instances, the softmax over the keys, the weighted sum of the
    /// raw exponentials with the values `(inst, keys, dim)` and the division per
    /// output. Returns the attention output `(inst, rows, dim)`.
    ///
    /// The scores are the products themselves. The model clamps them to the width of
    /// `clamps:scores`, the worst case of the queries and keys, which no score
    /// reaches, so that the model's scores are these on every input.
    pub fn attention(
        &mut self,
        site: &str,
        clamps: &str,
        (q, k, v): (Id, Id, Id),
        axes: Heads,
    ) -> Result<Id> {
        let (lq, lk) = (self.b.layout_of(q).clone(), self.b.layout_of(k).clone());
        let (inst, rows, keys) = (
            lq.axis(axes.inst)?.size,
            lq.axis(axes.rows)?.size,
            lk.axis(axes.keys)?.size,
        );
        let d = lq.axis("dim")?.size;
        let pair = Self::layout(&[(axes.inst, inst), (axes.rows, rows), (axes.keys, keys)])?;
        let row_layout = Self::layout(&[(axes.inst, inst), (axes.rows, rows)])?;
        self.b
            .scope("attention products", &format!("{site}.scores"));
        let (qn, kn, vn) = (
            self.b.name(q).to_string(),
            self.b.name(k).to_string(),
            self.b.name(v).to_string(),
        );
        let scores = self.b.matmul(
            &format!("{site}.scores"),
            (q, Operand::new(&qn, Some(axes.inst), axes.rows, "dim")),
            (k, Operand::new(&kn, Some(axes.inst), axes.keys, "dim")),
            &pair,
            "scores",
        )?;
        let diff_bits = difference_bits(self.clamp(&format!("{clamps}:scores"))?);
        let (e, sum) = self.softmax(site, scores, &row_layout, axes.keys, diff_bits)?;
        self.b.scope("attention products", &format!("{site}.out"));
        let en = self.b.name(e).to_string();
        let lo = Self::layout(&[(axes.inst, inst), (axes.rows, rows), ("dim", d)])?;
        let o = self.b.matmul(
            &format!("{site}.o"),
            (e, Operand::new(&en, Some(axes.inst), axes.rows, axes.keys)),
            (v, Operand::new(&vn, Some(axes.inst), "dim", axes.keys)),
            &lo,
            "activation",
        )?;
        let clamp = self.clamp(&format!("{clamps}:attend"))?;
        self.division(site, o, sum, "dim", keys, clamp)
    }

    /// The LayerNorm of Section 5 as amended on `x` of tokens by `lane`: the mean and
    /// the variance with their remainders in `[0, E)`, the mean range-checked to the
    /// width of the residual site which produced `x`, the variance to
    /// `VARIANCE_BITS`, the even exponent looked up at `s / 2`, the mantissa and its
    /// remainder checked directly, the reciprocal square root by `r − 1 ∈ [0, 2²⁰)` and
    /// two differences of 46 bits, and the output rescaled by the fixed shift
    /// `t + S_MAX / 2 − f` and range-checked to the width of the site.
    ///
    /// The sum `x` and the output have no clamp here. Their widths are the worst case
    /// of their operands, and the variance of every input is below `VARIANCE_BITS`
    /// (`bounds::worst_case`), so that each of these checks holds on every input the
    /// verifier accepts, and the model's clamps of both sites change nothing.
    pub fn layernorm(&mut self, site: &str, x: Id, residual: &str) -> Result<Id> {
        let ln = &self.params.layernorm;
        let (eps, mantissa, t) = (ln.eps_int, ln.mantissa_bits, ln.rsqrt_bits);
        let frac = self.params.formats.stream_frac_bits as i32;
        let lx = self.b.layout_of(x).clone();
        let tok = lx.without(&["lane"])?;
        let tok_axes: Vec<String> = tok.axes().iter().map(|a| a.name.clone()).collect();
        let width = F::from_u64(ln.width as u64);
        let mean_bits = self.clamp(&format!("{residual}:add"))?;
        let out_bits = self.clamp(&format!("{site}:layernorm"))?;
        let b = &mut self.b;
        b.scope("LayerNorm", site);
        let n = |s: &str| format!("{site}.{s}");
        let xs = b.sum(&n("sum"), x, "lane", "activation")?;
        let mean = b.advice(&n("mean"), &tok)?;
        let mean_rem = b.advice(&n("mean.rem"), &tok)?;
        b.zero_check(
            &n("mean"),
            &[(xs, F::ONE), (mean, -width), (mean_rem, F::NEG_ONE)],
        )?;
        b.range_lookup(&n("mean.rem:range"), "lnrem", mean_rem)?;
        b.range_check(mean, mean_bits, true)?;
        // `c = x − mask_lane · μ`, which is `mask_lane · (x − μ)` since the stream
        // vanishes on the padded lanes.
        let c = b.linear(
            &n("centred"),
            &lx,
            vec![term(x, F::ONE), term_masked(mean, F::NEG_ONE, &["lane"])],
            vec![],
            "activation",
        )?;
        let c2 = b.hadamard(&n("square"), c, c, "activation")?;
        let squares = b.sum(&n("squares"), c2, "lane", "activation")?;
        let var = b.advice(&n("var"), &tok)?;
        let var_rem = b.advice(&n("var.rem"), &tok)?;
        let tok_mask = b.mask(&tok)?;
        b.zero_check(
            &n("var"),
            &[
                (squares, F::ONE),
                (var, -width),
                (var_rem, F::NEG_ONE),
                (tok_mask, width * F::from_u64(eps as u64)),
            ],
        )?;
        b.range_lookup(&n("var.rem:range"), "lnrem", var_rem)?;
        b.range_check(var, VARIANCE_BITS, false)?;
        let s = b.advice(&n("exp"), &tok)?;
        let pa = b.advice(&n("pow.a"), &tok)?;
        let pc = b.advice(&n("pow.c"), &tok)?;
        let pf = b.advice(&n("pow.f"), &tok)?;
        b.lookup(
            &n("pow"),
            "lnpow",
            &[
                (s, F::TWO.inverse()),
                (pa, F::ONE),
                (pc, F::ONE),
                (pf, F::ONE),
            ],
        )?;
        let m = b.advice(&n("mantissa"), &tok)?;
        let m_rem = b.advice(&n("mantissa.rem"), &tok)?;
        let vpa = b.hadamard(&n("var.shifted"), var, pa, "activation")?;
        let mpc = b.hadamard(&n("mantissa.shifted"), m, pc, "activation")?;
        b.zero_check(
            &n("mantissa"),
            &[(vpa, F::ONE), (mpc, F::NEG_ONE), (m_rem, F::NEG_ONE)],
        )?;
        b.range_check(m_rem, S_MAX as u32, false)?;
        let m_gap = b.linear(
            &n("mantissa.gap"),
            &tok,
            vec![term(pc, F::ONE), term(m_rem, F::NEG_ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_gap, S_MAX as u32, false)?;
        let m_low = b.linear(
            &n("mantissa.low"),
            &tok,
            vec![term(m, F::ONE)],
            vec![(-pow2(mantissa - 2), tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_low, mantissa, false)?;
        let m_high = b.linear(
            &n("mantissa.high"),
            &tok,
            vec![term(m, F::NEG_ONE)],
            vec![(pow2(mantissa) - F::ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(m_high, mantissa, false)?;
        let r = b.advice(&n("rsqrt"), &tok)?;
        let r_low = b.linear(
            &n("rsqrt.low"),
            &tok,
            vec![term(r, F::ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(r_low, 20, false)?;
        let rr = b.hadamard(&n("rsqrt.sq"), r, r, "activation")?;
        let rrm = b.hadamard(&n("rsqrt.sqm"), rr, m, "activation")?;
        let rm = b.hadamard(&n("rsqrt.m"), r, m, "activation")?;
        let diff_a = b.linear(
            &n("rsqrt.a"),
            &tok,
            vec![term(rrm, F::NEG_ONE)],
            vec![(pow2(2 * t), tok_axes.clone())],
            "activation",
        )?;
        b.range_check(diff_a, 46, false)?;
        let diff_b = b.linear(
            &n("rsqrt.b"),
            &tok,
            vec![term(rm, F::TWO), term(m, F::ONE), term(diff_a, F::NEG_ONE)],
            vec![(F::NEG_ONE, tok_axes.clone())],
            "activation",
        )?;
        b.range_check(diff_b, 46, false)?;
        let cr = b.hadamard(&n("prod"), c, r, "activation")?;
        let crf = b.hadamard(&n("prod.scaled"), cr, pf, "activation")?;
        let out_shift = (t as i32 + S_MAX / 2 - frac) as u32;
        let (y, _) = b.rescale(site, crf, out_shift)?;
        b.range_check(y, out_bits, true)?;
        Ok(y)
    }

    /// The MLP of a block on the tokens `tok` and its third residual and LayerNorm:
    /// the GELU lookup bounds the first quotient, which needs no check.
    pub fn mlp(&mut self, site: &str, x2: Id, tok: Tokens) -> Result<Id> {
        let same = Tokens {
            free: tok.out,
            ..tok
        };
        let u = self.linear(
            &format!("{site}.mlp.in"),
            x2,
            same,
            "lane",
            "hidden",
            Bias::None,
        )?;
        self.b.scope("GELU", &format!("{site}.mlp"));
        let lu = self.b.layout_of(u).clone();
        let g = self.b.advice(&format!("{site}.mlp.gelu"), &lu)?;
        self.b.lookup(
            &format!("{site}.mlp.gelu"),
            "gelu",
            &[(u, F::ONE), (g, F::ONE)],
        )?;
        let z = self.linear(
            &format!("{site}.mlp.out"),
            g,
            same,
            "hidden",
            "lane",
            Bias::None,
        )?;
        self.b
            .scope("residual additions", &format!("{site}.mlp.residual"));
        let sum = self.b.combine(
            &format!("{site}.mlp.residual"),
            &[(x2, F::ONE), (z, F::ONE)],
            "stream",
        )?;
        self.layernorm(
            &format!("{site}.norm3"),
            sum,
            &format!("{site}.mlp.residual"),
        )
    }

    /// The `lane` axis of `x` split into `(head, dim)` in place.
    pub fn split_heads(&mut self, name: &str, x: Id) -> Result<Id> {
        let a = &self.params.arch;
        let lx = self.b.layout_of(x).clone();
        let mut axes = Vec::with_capacity(lx.ndim() + 1);
        for ax in lx.axes() {
            if ax.name == "lane" {
                axes.push(("head", a.H));
                axes.push(("dim", a.D));
            } else {
                axes.push((ax.name.as_str(), ax.size));
            }
        }
        let split = Self::layout(&axes)?;
        Ok(self
            .b
            .reshape(&format!("{name}.heads"), x, &split, "relabel")?)
    }

    /// `(.., head, dim)` merged back into `lane`.
    pub fn merge_heads(&mut self, name: &str, y: Id) -> Result<Id> {
        let e = self.params.arch.E;
        let ly = self.b.layout_of(y).clone();
        let n = ly.ndim();
        if n < 2 || ly.axes()[n - 2].name != "head" || ly.axes()[n - 1].name != "dim" {
            return Err(TabpfnError::Statement(format!(
                "{name}: no trailing (head, dim) in {}",
                ly.describe()
            )));
        }
        let mut axes: Vec<(&str, usize)> = ly.axes()[..n - 2]
            .iter()
            .map(|a| (a.name.as_str(), a.size))
            .collect();
        axes.push(("lane", e));
        let merged = Self::layout(&axes)?;
        Ok(self.b.reshape(name, y, &merged, "relabel")?)
    }
}
