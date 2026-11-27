//! The bounds of the integers which rest on the width of a parameter (plan,
//! Section 3.8, item 3), and the worst case of the sites without a proven clamp.
//!
//! The unclamped sites and the identity of every linear layer's rescale hold over the
//! integers because their terms are bounded. A committed parameter is bounded because
//! the verifier knows the checkpoint: the bounds are derived from the widths of its
//! weights, its biases and its column embeddings (`bounds`). A linear layer whose
//! accumulator could then reach the field is refused, since no range check of a node
//! bounds a sum computed modulo p.
//!
//! The scores, the sums and the LayerNorm outputs have no clamp in the proven
//! function, and the checks which follow them are sized by the width of their site.
//! `worst_case` refuses a checkpoint one of whose widths is below the worst case of
//! its operands (`model::widths`), or whose worst case leaves the constants of the
//! LayerNorm, so that every input the verifier accepts has a witness at these sites,
//! and refuses one whose LayerNorm relations could reach the field.

use std::collections::BTreeMap;

use super::setup::{CLIP_BITS, S_MAX, S_MIN, VARIANCE_BITS};
use super::{Result, TabpfnError};
use crate::model::Params;
use crate::model::tensor::{signed_bits, unsigned_bits};
use crate::model::widths::{self, Range};
use crate::poly::log2_ceil;

/// The bounds of a statement, from the widths of the checkpoint's parameters.
#[derive(Clone, Debug)]
pub struct Bounds {
    /// The bits of the widest value of each linear layer's rescale, both sides of
    /// `q · 2^s + r = x · Wᵀ + B`, by site.
    pub linear: BTreeMap<String, u32>,
    /// The bits of the stream after the embedding's addition.
    pub embed: u32,
    /// The bits of the widest value of the relations of a LayerNorm, over its sites.
    pub layernorm: u32,
}

/// The largest bits an integer of the field identities may have: their values are
/// below `2^63`, i.e. half of Goldilocks, in absolute value.
pub const FIELD_BITS: u32 = 63;

/// The bounds of the sites whose integers rest on the width of a parameter.
///
/// - The inputs of a linear layer are a LayerNorm output, an attention output, a
///   GELU output, a model input or the stream after the embedding, each bounded by
///   its range check, its lookup or the bound of the embedding below; their widest
///   is `x`.
/// - A linear layer `x · Wᵀ + B` of `n` inputs is below `n · 2^(w + x − 2) + 2^(b − 1)`,
///   i.e. of at most `⌈log2 n⌉ + w + x` bits and one more with a bias. Its unclamped
///   quotient is pinned by the proven clamp (`Arith::saturate`) to
///   `clamp + CLIP_BITS − 2` bits and its remainder to the shift, so that the other
///   side is of at most `clamp + CLIP_BITS − 2 + s + 1` bits.
/// - The embedding's addition `x_f + x_t + c`, which no range check follows, is of
///   at most `max(clamp_f, clamp_t, w_c) + 2` bits.
pub fn bounds(params: &Params) -> Result<Bounds> {
    let clamp = |key: &str| {
        params
            .clamp_bits
            .get(key)
            .copied()
            .ok_or_else(|| TabpfnError::Statement(format!("no clamp width for {key}")))
    };
    let gelu = params
        .gelu
        .iter()
        .map(|&v| signed_bits(v.abs()))
        .max()
        .unwrap_or(1);
    let (cf, ct) = (
        clamp("embed.features:linear")?,
        clamp("embed.target:linear")?,
    );
    let wc = params.column_embeddings.signed_bits();
    let embed = cf.max(ct).max(wc) + 2;
    let inputs = params
        .clamp_bits
        .iter()
        .filter(|(k, _)| {
            k.ends_with(":layernorm") || k.ends_with(":attend") || k.ends_with(":input")
        })
        .map(|(_, &b)| b)
        .chain([gelu, embed])
        .max()
        .unwrap_or(1);
    let mut linear = BTreeMap::new();
    for (site, layer) in &params.layers {
        let n_in = layer.weight.shape[1];
        let mut acc = log2_ceil(n_in) as u32 + layer.weight.signed_bits() + inputs;
        if let Some(b) = &layer.bias {
            acc = acc.max(b.signed_bits()) + 1;
        }
        let bits = acc.max(layer.clamp_bits + CLIP_BITS - 2 + layer.shift + 1);
        if bits >= FIELD_BITS {
            return Err(TabpfnError::Statement(format!(
                "{site}: the widths bound its rescale by 2^{bits}, not below the field"
            )));
        }
        linear.insert(site.clone(), bits);
    }
    let layernorm = worst_case(params, None)?;
    Ok(Bounds {
        linear,
        embed,
        layernorm,
    })
}

/// The bits of the reciprocal square root of a LayerNorm, which `Arith::layernorm`
/// checks by `r − 1 ∈ [0, 2^20)`.
const RSQRT_BITS: u32 = 20;

// The relations of a LayerNorm which do not depend on the checkpoint stay below the
// field: the variance shifted left for the mantissa, and the mantissa of at most 30
// bits (`Ops::new`) shifted left with its remainder.
const _: () = assert!(VARIANCE_BITS + S_MIN.unsigned_abs() < FIELD_BITS);
const _: () = assert!(30 + S_MAX.unsigned_abs() + 1 < FIELD_BITS);
const _: () = assert!(S_MIN % 2 == 0 && S_MAX % 2 == 0 && S_MIN < 0 && S_MAX > 0);

/// Whether every input the verifier accepts has a witness at the sites without a
/// proven clamp, and whether the relations of the LayerNorm hold over the integers:
/// an error otherwise. Returns the bits of the widest value of those relations.
///
/// `entering` is the width of the stream which enters block 0 in place of the
/// embedding, the context of TACO's predictor in the one-time phase.
///
/// *Completeness.* Each width of a score, a sum or a LayerNorm output is at least the
/// worst case of its operands (`widths::worst_case`), and that of a LayerNorm output
/// is that worst case exactly, so that the terms of a sum are bounded by the checks
/// the graph makes: the range check of a LayerNorm output, the proven clamp of a
/// linear layer and of TACO's context, and the column embeddings, which are checked
/// here against the clamp of their input site. With `M` the worst magnitude of the
/// input of a LayerNorm, its mean is within the width of the sum, its variance is at
/// most `M² + ε`, which must be below `2^VARIANCE_BITS`, and its even exponent is
/// then within `[S_MIN, S_MAX]`.
///
/// *Soundness.* With `b` the width of the sum, the input and the mean have a
/// magnitude of at most `2^(b − 1)` and a centred value of at most `2^b`, so that
/// - the sum of the squares is below `E · 4^b`, and the variance times `E`, with its
///   remainder, below `2 E · 2^VARIANCE_BITS`;
/// - the output product `c · r · 2^((S_MAX − s) / 2)` is below
///   `2^(b + 20 + (S_MAX − S_MIN) / 2)`, whatever exponent the prover looks up, and
///   the other side of its rescale below `2^(out + t + S_MAX / 2 − f)`.
///
/// Each must be below `2^63`. The other relations are bounded by the constants above.
pub fn worst_case(params: &Params, entering: Option<u32>) -> Result<u32> {
    let statement = |e: String| TabpfnError::Statement(e);
    let worst = widths::worst_case(params, entering).map_err(|e| statement(e.to_string()))?;
    let ln = &params.layernorm;
    let ln_bits = widths::layernorm_bound(params)
        .map(|m| Range::symmetric(m).width())
        .map_err(|e| statement(e.to_string()))?;
    for (key, bits) in worst.bits() {
        let declared = params.clamp_bits[key];
        if declared < bits || key.ends_with(":layernorm") && declared != ln_bits {
            return Err(statement(format!(
                "{key}: a width of {declared} bits, where the worst case of its operands is of {bits}"
            )));
        }
    }
    let columns = "input.column_embeddings:input";
    let bound = params
        .clamp_bits
        .get(columns)
        .map(|&b| 1i64 << (b - 1))
        .ok_or_else(|| statement(format!("no clamp width for {columns}")))?;
    if params
        .column_embeddings
        .data
        .iter()
        .any(|v| !(-bound..bound).contains(v))
    {
        return Err(statement(format!(
            "the column embeddings are not within the clamp of {columns}"
        )));
    }
    // The exponents the variances can take, from that of ε up to that of the widest,
    // and the root `r ≤ 2^(t − (k − 2) / 2)` of a mantissa of at least `2^(k − 2)`.
    let (k, t) = (ln.mantissa_bits as i32, ln.rsqrt_bits);
    let even_up = |s: i32| s + (s & 1);
    let lanes = log2_ceil(ln.width) as u32;
    if even_up(unsigned_bits(ln.eps_int.max(1)) as i32 - k) < S_MIN
        || even_up(VARIANCE_BITS as i32 - k) > S_MAX
        || 2 * t + 2 > 2 * RSQRT_BITS + k as u32
        || VARIANCE_BITS + lanes + 1 >= FIELD_BITS
    {
        return Err(statement(format!(
            "a LayerNorm of ε = {}, a mantissa of {k} bits and a root of {t} is outside the exponents {S_MIN} to {S_MAX}",
            ln.eps_int
        )));
    }
    let frac = params.formats.stream_frac_bits;
    let out_shift = t + (S_MAX as u32) / 2 - frac;
    let pf = ((S_MAX - S_MIN) / 2) as u32;
    let mut widest = 0;
    for (key, range) in worst.range.iter().filter(|(k, _)| k.ends_with(":add")) {
        // The embedding's sum feeds no LayerNorm.
        if !key.contains(".residual:") {
            continue;
        }
        let m = range.magnitude();
        let variance = m * m + ln.eps_int as u128;
        if variance >= 1u128 << VARIANCE_BITS {
            return Err(statement(format!(
                "{key}: a variance of up to 2^{} bits, beyond the {VARIANCE_BITS} of the arithmetisation",
                128 - variance.leading_zeros()
            )));
        }
        let b = params.clamp_bits[key];
        let squares = 2 * b + lanes;
        let product = (b + RSQRT_BITS + pf).max(ln_bits + out_shift);
        widest = widest.max(squares).max(product);
        if squares.max(product) >= FIELD_BITS {
            return Err(statement(format!(
                "{key}: the widths bound its LayerNorm by 2^{}, not below the field",
                squares.max(product)
            )));
        }
        debug_assert!(m <= Range::of_width(b).neg);
    }
    Ok(widest)
}
