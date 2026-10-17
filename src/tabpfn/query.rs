//! The graph of a query (plan, Sections 2, 5 and 7, M5): phase B of one test row of
//! the v2 model against the cache of a training set, every operation of Section 5 as
//! amended at M3 and M4, on the patterns of `gkr::toy`.
//!
//! The tensors of a row are over its `C` columns, the `G` feature groups and the
//! target, with `lane` the `E = 192` lanes of the stream (padded to 256), `hidden`
//! the 768 of the MLP (padded to 1024), and `head` and `dim` the 6 heads of 32 lanes
//! a head split makes of `lane`. The embedding computes the features' tokens and the
//! target's token on all `C` columns, from public inputs which are zero off their
//! column, adds the target's bias at its column only, through a public one-hot, and
//! reads the column embeddings of `com_W` through a public selection of the first
//! `G` rows. The feature attention of a block is batched over the heads, the queries
//! and keys being transposed from `(column, head, dim)` to `(head, column, dim)`. The
//! item attention reads the block's head-0 keys and values, slices of the cache at
//! an index of `kv` and `block`, and is batched over the columns, the six query
//! heads being the free axis of the queries, so that the shared operand of the plan
//! needs no instance axis of its own. The last block keeps the target column only,
//! as a column axis of size 1, and the head reads that token. A head split, a
//! transpose, a slice and an axis of size 1 are relabelings of variables, which cost
//! nothing in the proof.
//!
//! As in the toy, the proven function has no clamp at the sites whose output no
//! range check bounds: the residual additions, the embedding's addition of the column
//! embeddings, the scores, and the linear layers which a GELU lookup follows, whose
//! quotient the lookup bounds to the table's 20 bits. It agrees with v2 wherever
//! those clamps do not clip, which they never do on the exported runs (`model.md`).

use p3_field::{Field, PrimeCharacteristicRing};

use super::setup::{S_MAX, VARIANCE_BITS, exp_table, gelu_table, lnpow_table, lnrem_table};
use super::{Result, TabpfnError};
use crate::gkr::graph::{pow2, term, term_masked};
use crate::gkr::{Builder, CommitPolicy, Graph, Id};
use crate::logup::Grouping;
use crate::model::Params;
use crate::poly::{F, Layout};
use crate::sumcheck::matmul::Operand;

/// What the graph of a query depends on besides the parameters' metadata: the sizes
/// of the training set and of the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryDims {
    /// Training rows, i.e. cached keys per column.
    pub n: usize,
    /// Feature groups; the row has `C = G + 1` columns.
    pub g: usize,
}

impl QueryDims {
    pub fn columns(&self) -> usize {
        self.g + 1
    }
}

/// How the bias of a linear layer enters its accumulator.
enum Bias {
    None,
    /// Repeated over the real tokens.
    Tokens,
    /// At the column of a public one-hot only.
    Row(Id),
}

pub struct QueryGraph<'a> {
    params: &'a Params,
    dims: QueryDims,
    b: Builder,
}

/// The exponential's index has 16 bits and its remainder 7.
const EXP_BITS: u32 = 16;
const EXP_SHIFT: u32 = 7;

impl<'a> QueryGraph<'a> {
    fn clamp(&self, key: &str) -> Result<u32> {
        self.params
            .clamp_bits
            .get(key)
            .copied()
            .ok_or_else(|| TabpfnError::Statement(format!("no clamp width for {key}")))
    }

    fn layout(axes: &[(&str, usize)]) -> Result<Layout> {
        Ok(Layout::new(axes)?)
    }

    /// `q = ⌊(x · Wᵀ + B) / 2^s⌋` on the tokens `tok` of `x`, with the remainder
    /// range-checked, and the quotient range-checked to its clamp when `check`.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &mut self,
        site: &str,
        x: Id,
        (tok, out_tok): (&str, &str),
        in_axis: &str,
        out_axis: &str,
        bias: Bias,
        check: bool,
    ) -> Result<Id> {
        let layer = self
            .params
            .layers
            .get(site)
            .ok_or_else(|| TabpfnError::Statement(format!("no layer {site}")))?;
        let (n_out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
        let tokens = self.b.layout_of(x).axis(tok)?.size;
        let out = Self::layout(&[(out_tok, tokens), (out_axis, n_out)])?;
        self.b.scope("linear layers", site);
        let w = self.b.param(
            &format!("{site}.w"),
            &Self::layout(&[("out", n_out), ("in", n_in)])?,
        )?;
        let xn = self.b.name(x).to_string();
        let wn = self.b.name(w).to_string();
        let mm = self.b.matmul(
            &format!("{site}.mm"),
            (x, Operand::new(&xn, None, tok, in_axis)),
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
                    vec![term(mm, F::ONE), term_masked(bias, F::ONE, &[out_tok])],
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
                    vec![term_masked(bias, F::ONE, &[out_tok])],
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
        if check {
            self.b.range_check(q, layer.clamp_bits, true)?;
        }
        Ok(q)
    }

    /// The softmax of v2 on `scores` over the axis `key`, rows `rows`: the committed
    /// maximum and its product tree, the exponential remainder in the table of 7
    /// bits, the select of the pairs beyond the table, the lookup of
    /// `(ι, e, σ)` and the row sums. Returns the exponentials and their sums.
    fn softmax(
        &mut self,
        site: &str,
        scores: Id,
        rows: &Layout,
        key: &str,
        score_bits: u32,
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
        self.b.range_check(rho, EXP_SHIFT, false)?;
        let inv = pow2(EXP_SHIFT).inverse();
        let h = self.b.combine(
            &format!("{site}.h"),
            &[(diff, inv), (rho, -inv)],
            "activation",
        )?;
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
            .range_check(over, score_bits.saturating_sub(EXP_SHIFT).max(1), false)?;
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
    /// `S − 1 − ρ` range-checked to the width of the row sums and `y` to the clamp
    /// of the attention output. Returns `y`.
    fn division(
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
        self.b.range_check(y, clamp, true)?;
        Ok(y)
    }

    /// The LayerNorm of Section 5 as amended on `x` of `(column, lane)`: the mean and
    /// the variance with their remainders in `[0, E)`, the mean range-checked to the
    /// clamp of the residual site which produced `x`, the variance to its calibrated
    /// width, the even exponent looked up at `s / 2`, the mantissa and its remainder
    /// checked directly, the reciprocal square root by `r − 1 ∈ [0, 2²⁰)` and two
    /// differences of 46 bits, and the output rescaled by the fixed shift
    /// `t + S_MAX / 2 − f` and range-checked to the clamp of the site.
    fn layernorm(&mut self, site: &str, x: Id, residual: &str) -> Result<Id> {
        let ln = &self.params.layernorm;
        let (eps, mantissa, t) = (ln.eps_int, ln.mantissa_bits, ln.rsqrt_bits);
        let frac = self.params.formats.stream_frac_bits as i32;
        let lx = self.b.layout_of(x).clone();
        let columns = lx.axis("column")?.size;
        let tok = Self::layout(&[("column", columns)])?;
        let tok_axes = vec!["column".to_string()];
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

    /// `(column, lane)` to `(column, head, dim)`, and on to `(head, column, dim)`.
    fn heads(&mut self, name: &str, x: Id, column: &str, transpose: bool) -> Result<Id> {
        let a = &self.params.arch;
        let columns = self.b.layout_of(x).axis(column)?.size;
        let split = Self::layout(&[(column, columns), ("head", a.H), ("dim", a.D)])?;
        let h = self
            .b
            .reshape(&format!("{name}.heads"), x, &split, "relabel")?;
        if !transpose {
            return Ok(h);
        }
        Ok(self
            .b
            .transpose(&format!("{name}.t"), h, &["head", column, "dim"], "relabel")?)
    }

    /// The feature attention of block `i`, its residual and the first LayerNorm. In
    /// the last block the target column is the only query and the result has one
    /// column.
    fn feature_block(&mut self, i: usize, x: Id, last: bool) -> Result<Id> {
        let site = format!("block{i}.feature");
        let a = self.params.arch.clone();
        let c = self.dims.columns();
        let x_q = if last {
            let t = self.b.select(
                &format!("{site}.target"),
                x,
                &[("column", c - 1)],
                "relabel",
            )?;
            let one = Self::layout(&[("column", 1), ("lane", a.E)])?;
            self.b
                .reshape(&format!("{site}.target.column"), t, &one, "relabel")?
        } else {
            x
        };
        let to = ("column", "column");
        let q = self.linear(
            &format!("{site}.q"),
            x_q,
            to,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let k = self.linear(
            &format!("{site}.k"),
            x,
            ("column", "kcol"),
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let v = self.linear(
            &format!("{site}.v"),
            x,
            ("column", "kcol"),
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let qt = self.heads(&format!("{site}.q"), q, "column", true)?;
        let kt = self.heads(&format!("{site}.k"), k, "kcol", true)?;
        let vt = self.heads(&format!("{site}.v"), v, "kcol", true)?;
        let queries = self.b.layout_of(q).axis("column")?.size;
        let pair = Self::layout(&[("head", a.H), ("column", queries), ("kcol", c)])?;
        let rows = Self::layout(&[("head", a.H), ("column", queries)])?;
        self.b
            .scope("attention products", &format!("{site}.scores"));
        let (qn, kn, vn) = (
            self.b.name(qt).to_string(),
            self.b.name(kt).to_string(),
            self.b.name(vt).to_string(),
        );
        let scores = self.b.matmul(
            &format!("{site}.scores"),
            (qt, Operand::new(&qn, Some("head"), "column", "dim")),
            (kt, Operand::new(&kn, Some("head"), "kcol", "dim")),
            &pair,
            "scores",
        )?;
        let score_bits = self.clamp(&format!("{site}:scores"))?;
        let (e, sum) = self.softmax(&site, scores, &rows, "kcol", score_bits)?;
        self.b.scope("attention products", &format!("{site}.out"));
        let en = self.b.name(e).to_string();
        let lo = Self::layout(&[("head", a.H), ("column", queries), ("dim", a.D)])?;
        let o = self.b.matmul(
            &format!("{site}.o"),
            (e, Operand::new(&en, Some("head"), "column", "kcol")),
            (vt, Operand::new(&vn, Some("head"), "dim", "kcol")),
            &lo,
            "activation",
        )?;
        let clamp = self.clamp(&format!("{site}:attend"))?;
        let y = self.division(&site, o, sum, "dim", c, clamp)?;
        let yt = self.b.transpose(
            &format!("{site}.y.t"),
            y,
            &["column", "head", "dim"],
            "relabel",
        )?;
        let merged = Self::layout(&[("column", queries), ("lane", a.E)])?;
        let ym = self
            .b
            .reshape(&format!("{site}.y.merged"), yt, &merged, "relabel")?;
        let out = self.linear(
            &format!("{site}.out"),
            ym,
            to,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        self.b
            .scope("residual additions", &format!("{site}.residual"));
        let sum = self.b.combine(
            &format!("{site}.residual"),
            &[(x_q, F::ONE), (out, F::ONE)],
            "stream",
        )?;
        self.layernorm(&format!("block{i}.norm1"), sum, &format!("{site}.residual"))
    }

    /// The item attention of block `i` against the cache, the second residual and
    /// LayerNorm, the MLP and the third residual and LayerNorm.
    fn item_block(&mut self, i: usize, x: Id, cache: Id, last: bool) -> Result<Id> {
        let site = format!("block{i}");
        let item = format!("{site}.item.test");
        let a = self.params.arch.clone();
        let (n, c) = (self.dims.n, self.dims.columns());
        let columns = self.b.layout_of(x).axis("column")?.size;
        let to = ("column", "column");
        let q = self.linear(
            &format!("{site}.item.q"),
            x,
            to,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        let qh = self.heads(&format!("{site}.item.q"), q, "column", false)?;
        // The head-0 keys and values of the block, slices of the cache.
        let mut kv = Vec::with_capacity(2);
        for (j, part) in ["keys", "values"].iter().enumerate() {
            let name = format!("{site}.cache.{part}");
            let t = if last {
                let s = self.b.select(
                    &name,
                    cache,
                    &[("kv", j), ("block", i), ("column", c - 1)],
                    "relabel",
                )?;
                let one = Self::layout(&[("column", 1), ("key", n), ("dim", a.D)])?;
                self.b
                    .reshape(&format!("{name}.column"), s, &one, "relabel")?
            } else {
                self.b
                    .select(&name, cache, &[("kv", j), ("block", i)], "relabel")?
            };
            kv.push(t);
        }
        let (keys, values) = (kv[0], kv[1]);
        self.b
            .scope("attention products", &format!("{item}.scores"));
        let pair = Self::layout(&[("column", columns), ("head", a.H), ("key", n)])?;
        let rows = Self::layout(&[("column", columns), ("head", a.H)])?;
        let (qn, kn, vn) = (
            self.b.name(qh).to_string(),
            self.b.name(keys).to_string(),
            self.b.name(values).to_string(),
        );
        let scores = self.b.matmul(
            &format!("{item}.scores"),
            (qh, Operand::new(&qn, Some("column"), "head", "dim")),
            (keys, Operand::new(&kn, Some("column"), "key", "dim")),
            &pair,
            "scores",
        )?;
        let score_bits = self.clamp(&format!("{item}:scores"))?;
        let (e, sum) = self.softmax(&item, scores, &rows, "key", score_bits)?;
        self.b.scope("attention products", &format!("{item}.out"));
        let en = self.b.name(e).to_string();
        let lo = Self::layout(&[("column", columns), ("head", a.H), ("dim", a.D)])?;
        let o = self.b.matmul(
            &format!("{item}.o"),
            (e, Operand::new(&en, Some("column"), "head", "key")),
            (values, Operand::new(&vn, Some("column"), "dim", "key")),
            &lo,
            "activation",
        )?;
        let clamp = self.clamp(&format!("{item}:attend"))?;
        let y = self.division(&item, o, sum, "dim", n, clamp)?;
        let merged = Self::layout(&[("column", columns), ("lane", a.E)])?;
        let ym = self
            .b
            .reshape(&format!("{item}.y.merged"), y, &merged, "relabel")?;
        let out = self.linear(
            &format!("{site}.item.out"),
            ym,
            to,
            "lane",
            "lane",
            Bias::None,
            true,
        )?;
        self.b
            .scope("residual additions", &format!("{site}.item.residual"));
        let sum = self.b.combine(
            &format!("{site}.item.residual"),
            &[(x, F::ONE), (out, F::ONE)],
            "stream",
        )?;
        let x2 = self.layernorm(
            &format!("{site}.norm2"),
            sum,
            &format!("{site}.item.residual"),
        )?;
        // The MLP: the GELU lookup bounds the first quotient, which needs no check.
        let u = self.linear(
            &format!("{site}.mlp.in"),
            x2,
            to,
            "lane",
            "hidden",
            Bias::None,
            false,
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
            to,
            "hidden",
            "lane",
            Bias::None,
            true,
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

    /// The embedding of the row on its `C` columns.
    fn embed(&mut self) -> Result<Id> {
        let a = self.params.arch.clone();
        let c = self.dims.columns();
        let fpg = 2 * a.features_per_group;
        let n_target = self
            .params
            .layers
            .get("embed.target")
            .ok_or_else(|| TabpfnError::Statement("no layer embed.target".into()))?
            .weight
            .shape[1];
        self.b.scope("proof: input", "input");
        let features = self.b.input(
            "in.features",
            &Self::layout(&[("column", c), ("feature", fpg)])?,
        )?;
        let targets = self.b.input(
            "in.targets",
            &Self::layout(&[("column", c), ("target", n_target)])?,
        )?;
        let onehot = self
            .b
            .input("in.target_row", &Self::layout(&[("column", c)])?)?;
        let select = self.b.input(
            "in.columns",
            &Self::layout(&[("column", c), ("group", a.max_groups)])?,
        )?;
        let to = ("column", "column");
        let xf = self.linear(
            "embed.features",
            features,
            to,
            "feature",
            "lane",
            Bias::None,
            true,
        )?;
        let xt = self.linear(
            "embed.target",
            targets,
            to,
            "target",
            "lane",
            Bias::Row(onehot),
            true,
        )?;
        self.b.scope("linear layers", "embed.column");
        let columns = self.b.param(
            "embed.columns",
            &Self::layout(&[("group", a.max_groups), ("lane", a.E)])?,
        )?;
        let lx = Self::layout(&[("column", c), ("lane", a.E)])?;
        let ce = self.b.matmul(
            "embed.column",
            (select, Operand::new("in.columns", None, "column", "group")),
            (
                columns,
                Operand::new("embed.columns", None, "lane", "group"),
            ),
            &lx,
            "activation",
        )?;
        self.b.scope("residual additions", "embed.column");
        Ok(self.b.combine(
            "embed",
            &[(xf, F::ONE), (xt, F::ONE), (ce, F::ONE)],
            "stream",
        )?)
    }

    /// The graph of a query under a commit policy, in limbs of `limb_bits` bits.
    pub fn build(
        params: &'a Params,
        dims: QueryDims,
        policy: CommitPolicy,
        limb_bits: u32,
        grouping: Grouping,
    ) -> Result<Graph> {
        if !params.formats.deferred_division || params.formats.qk_frac_bits != Some(8) {
            return Err(TabpfnError::Statement(format!(
                "the query graph proves v2, not {}",
                params.config_name
            )));
        }
        let (f, at) = (
            params.formats.stream_frac_bits,
            params.formats.attn_out_frac_bits,
        );
        if f != at || params.tables.exp_body.shift != EXP_SHIFT {
            return Err(TabpfnError::Statement(
                "the division and the exponential index of v2 as exported".into(),
            ));
        }
        // The index has 16 bits, and the width of the row sums in the division
        // assumes exponentials of at most 2^16, i.e. 16 fractional bits.
        let exp = &params.exp_body;
        if params.tables.exp_body.size != 1 << EXP_BITS
            || params.formats.exp_out_frac_bits != 16
            || exp.iter().any(|&e| !(0..=1 << 16).contains(&e))
        {
            return Err(TabpfnError::Statement(format!(
                "an exponential table of {} entries in [0, 2^16] expected",
                1 << EXP_BITS
            )));
        }
        let a = &params.arch;
        if dims.g == 0 || dims.g > a.max_groups || a.H * a.D != a.E {
            return Err(TabpfnError::Statement(format!("dimensions {dims:?}")));
        }
        let mut q = Self {
            params,
            dims,
            b: Builder::new(policy, limb_bits),
        };
        q.b.scope("proof: tables", "tables");
        q.b.committed_table(exp_table(params)?)?;
        q.b.committed_table(gelu_table(params)?)?;
        q.b.table(lnpow_table()?)?;
        q.b.table(lnrem_table(params))?;
        let c = dims.columns();
        let mut x = q.embed()?;
        q.b.scope("proof: input", "cache");
        let cache = q.b.input(
            "cache",
            &Self::layout(&[
                ("kv", 2),
                ("block", a.L),
                ("column", c),
                ("key", dims.n),
                ("dim", a.D),
            ])?,
        )?;
        for i in 0..a.L {
            let last = i + 1 == a.L;
            x = q.feature_block(i, x, last)?;
            x = q.item_block(i, x, cache, last)?;
        }
        let u = q.linear(
            "head.in",
            x,
            ("column", "column"),
            "lane",
            "hidden",
            Bias::Tokens,
            false,
        )?;
        q.b.scope("GELU", "head");
        let lu = q.b.layout_of(u).clone();
        let g = q.b.advice("head.gelu", &lu)?;
        q.b.lookup("head.gelu", "gelu", &[(u, F::ONE), (g, F::ONE)])?;
        let logits = q.linear(
            "head.out",
            g,
            ("column", "column"),
            "hidden",
            "logit",
            Bias::Tokens,
            true,
        )?;
        q.b.output(logits);
        Ok(q.b.finish(grouping)?)
    }
}
