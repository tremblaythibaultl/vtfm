//! The widths of the sites whose clamp no proof contains: the scores, the residual
//! sums, the embedding's sum and the LayerNorm outputs.
//!
//! The model clamps these sites as it clamps every other, but the graphs prove no
//! clamp there (`tabpfn::arith`): they prove the function without it, under checks
//! sized by the width of the site. The two agree on every input, and every input has
//! a witness, provided no value of the site can leave its width. A calibrated width
//! does not give this: a training set whose scores exceed it has no proof. The widths
//! of these sites are therefore not read from the parameter file. They are the worst
//! case of the operands of each site, which the clamps of the linear layers bound for
//! every input (`worst_case`), and `Params::from_file` overwrites the file's with them,
//! so that the model, the graphs and the digest of `com_W` read the same.
//!
//! A value of `b` signed bits is in `[−2^(b − 1), 2^(b − 1) − 1]`, and a site whose
//! values are in `[−n, p]` takes the least width whose range holds both ends
//! (`Range::width`).
//!
//! - *Scores.* A score is a sum of `D` products of a query and a key, each the output
//!   of a clamped linear layer, of `bq` and `bk` bits. A product is at most
//!   `2^(bq + bk − 2)`, that of the two lower ends, and above `−2^(bq + bk − 2)`. The
//!   bound `M = D · 2^(bq + bk − 2)` is rounded up to a power of two, i.e. the width
//!   is `bq + bk + ⌈log2 D⌉` bits. The rounding makes `M = 2^(b − 2)` for the width
//!   `b`, which the softmax relies on: a score is in `(−M, M]`, and the difference of
//!   two scores is below `2 M = 2^(b − 1)`.
//! - *LayerNorm outputs.* An output is below `√E · 2^f + 1` in magnitude whatever its
//!   input (`layernorm_bound`), i.e. of 17 bits for `E = 192` and `f = 12`.
//! - *Sums.* A residual sum adds the output of a linear layer to a LayerNorm output,
//!   or, in block 0, to the stream which enters the model; the embedding's sum adds a
//!   column embedding to the output of `embed.features`. Its range is the sum of the
//!   ranges of its terms, i.e. its width one bit above the wider term.
//!
//! The sum which a proven clamp follows, that of TACO's MLP between the compressor
//! and the predictor (`MLP_RESIDUAL`), keeps the calibrated width of its file.

use std::collections::BTreeMap;

use super::export::{ExportError, Params};
use super::ops::isqrt;
use super::taco_export::MLP_RESIDUAL;

type Result<T> = std::result::Result<T, ExportError>;

fn invalid(message: String) -> ExportError {
    ExportError::Invalid(message)
}

/// The integers from `−neg` to `pos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub neg: u128,
    pub pos: u128,
}

impl Range {
    /// The range of a clamp of `bits` signed bits, `[−2^(bits − 1), 2^(bits − 1) − 1]`.
    pub fn of_width(bits: u32) -> Self {
        Self {
            neg: 1u128 << (bits - 1),
            pos: (1u128 << (bits - 1)) - 1,
        }
    }

    /// `[−m, m]`.
    pub fn symmetric(m: u128) -> Self {
        Self { neg: m, pos: m }
    }

    /// The range of a sum of a value of each range.
    pub fn plus(self, other: Self) -> Self {
        Self {
            neg: self.neg + other.neg,
            pos: self.pos + other.pos,
        }
    }

    /// The least range which holds both.
    pub fn union(self, other: Self) -> Self {
        Self {
            neg: self.neg.max(other.neg),
            pos: self.pos.max(other.pos),
        }
    }

    /// The least width whose clamp holds the range.
    pub fn width(self) -> u32 {
        let bits = |m: u128| 128 - m.leading_zeros();
        // −neg ≥ −2^(b − 1) and pos ≤ 2^(b − 1) − 1.
        (bits(self.neg.saturating_sub(1)) + 1).max(bits(self.pos) + 1)
    }

    /// The largest magnitude of a value of the range.
    pub fn magnitude(self) -> u128 {
        self.neg.max(self.pos)
    }
}

/// The worst case of the sites without a proven clamp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorstCase {
    /// The range of each site, by its `site:op` key.
    pub range: BTreeMap<String, Range>,
}

impl WorstCase {
    /// The width of each site.
    pub fn bits(&self) -> impl Iterator<Item = (&String, u32)> {
        self.range.iter().map(|(k, r)| (k, r.width()))
    }
}

/// A bound of the magnitude of every LayerNorm output: `⌊√E · 2^f⌋ + 2`.
///
/// With `c` a centred value, `Q` the sum of the squares and `V = ⌊Q / E⌋ + ε` the
/// variance, `ε ≥ 1` gives `E · V > Q ≥ c²`. The mantissa `m` and the even exponent
/// `s` have `m · 2^s ≤ V < m · 2^s · (1 + 2^(2 − k))` for a mantissa of `k` bits, and
/// `r ≤ 2^t / √m`, so that the output `⌊c · r / 2^(t + s/2 − f)⌋` is below
/// `√E · 2^f · (1 + 2^(1 − k))` in magnitude, and its floor within one of it. The
/// second term is below 1 when `E · 4^f < 4^(k − 1)`, which is checked.
pub fn layernorm_bound(params: &Params) -> Result<u128> {
    let ln = &params.layernorm;
    let (e, f, k) = (
        ln.width as u128,
        params.formats.stream_frac_bits,
        ln.mantissa_bits,
    );
    if ln.eps_int < 1 || k < 3 || 2 * f >= 60 || (e << (2 * f)) >= 1u128 << (2 * (k - 1)).min(62) {
        return Err(invalid(format!(
            "no bound of the LayerNorm outputs for E = {e}, f = {f}, ε = {} and a mantissa of {k} bits",
            ln.eps_int
        )));
    }
    Ok(isqrt((e << (2 * f)) as i64) as u128 + 2)
}

/// The worst case of every site of `params` whose clamp no proof contains, from the
/// clamps of its linear layers and of its column embeddings. `entering` is the width
/// of a stream which enters block 0 in place of the embedding, when there is one: the
/// context of TACO's predictor, of the width of the proven clamp of its MLP.
pub fn worst_case(params: &Params, entering: Option<u32>) -> Result<WorstCase> {
    let clamp = |key: String| {
        params
            .clamp_bits
            .get(&key)
            .copied()
            .filter(|&b| (1..=62).contains(&b))
            .ok_or_else(|| invalid(format!("no clamp width for {key}")))
    };
    let linear = |site: &str| clamp(format!("{site}:linear")).map(Range::of_width);
    let ln_out = Range::symmetric(layernorm_bound(params)?);
    // What a residual sum of a later block reads: a LayerNorm output within the
    // range check of its width.
    let ln = Range::of_width(ln_out.width());
    let columns = clamp("input.column_embeddings:input".into()).map(Range::of_width)?;
    let embed = linear("embed.features")?.plus(columns);
    // The stream of block 0: the feature columns, the target column, and the stream
    // which enters in place of both.
    let mut stream = embed.union(linear("embed.target")?);
    if let Some(bits) = entering {
        stream = stream.union(Range::of_width(bits));
    }
    // `D` products of a query and a key: at most that of their lower ends, rounded
    // up to a power of two, and above its opposite.
    let scores = |q: Range, k: Range| {
        let m = (params.arch.D as u128 * q.neg * k.neg).next_power_of_two();
        Range { neg: m - 1, pos: m }
    };
    let mut out = BTreeMap::new();
    for key in params.clamp_bits.keys() {
        let Some((site, op)) = key.rsplit_once(':') else {
            continue;
        };
        let parts: Vec<&str> = site.split('.').collect();
        let block = parts[0];
        let first = block == "block0";
        let range = match (op, &parts[1..]) {
            ("add", _) if site == MLP_RESIDUAL => continue,
            ("add", ["column"]) if block == "embed" => embed,
            ("add", ["feature", "residual"]) => {
                (if first { stream } else { ln }).plus(linear(&format!("{block}.feature.out"))?)
            }
            ("add", [part @ ("item" | "mlp"), "residual"]) => {
                ln.plus(linear(&format!("{block}.{part}.out"))?)
            }
            ("scores", ["feature"]) => scores(
                linear(&format!("{block}.feature.q"))?,
                linear(&format!("{block}.feature.k"))?,
            ),
            ("scores", ["item", "train" | "test"]) => scores(
                linear(&format!("{block}.item.q"))?,
                linear(&format!("{block}.item.k"))?,
            ),
            ("layernorm", ["norm1" | "norm2" | "norm3"]) => ln_out,
            ("add" | "scores" | "layernorm", _) => {
                return Err(invalid(format!("no worst case for the site {key}")));
            }
            _ => continue,
        };
        if !block.starts_with("block") && block != "embed" || range.width() > 62 {
            return Err(invalid(format!("no worst case for the site {key}")));
        }
        out.insert(key.clone(), range);
    }
    Ok(WorstCase { range: out })
}

/// The widths of the sites without a proven clamp set to their worst case
/// (`worst_case`), in place of those of the file.
pub fn apply(params: &mut Params, entering: Option<u32>) -> Result<()> {
    let worst = worst_case(params, entering)?;
    for (key, bits) in worst.bits() {
        params.clamp_bits.insert(key.clone(), bits);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_width_of_a_range() {
        assert_eq!(Range::symmetric(0).width(), 1);
        assert_eq!(Range::symmetric(1).width(), 2);
        for bits in 1..40 {
            assert_eq!(Range::of_width(bits).width(), bits);
        }
        // The upper end of a clamp is one short of the magnitude of its lower end.
        assert_eq!(Range::symmetric(1 << 16).width(), 18);
        assert_eq!(Range::symmetric((1 << 16) - 1).width(), 17);
        // Two terms: one bit above the wider.
        let sum = |a: u32, b: u32| Range::of_width(a).plus(Range::of_width(b)).width();
        assert_eq!(sum(17, 22), 23);
        assert_eq!(sum(17, 17), 18);
        assert_eq!(sum(20, 15), 21);
        // The LayerNorm outputs of E = 192 lanes at 12 fractional bits.
        assert_eq!(Range::symmetric(56_757).width(), 17);
    }
}
