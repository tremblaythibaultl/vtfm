//! The bounds of the integers which rest on the width of a parameter (plan,
//! Section 3.8, item 3).
//!
//! The unclamped sites and the identity of every linear layer's rescale hold over the
//! integers because their terms are bounded. A committed parameter is bounded because
//! the verifier knows the checkpoint: the bounds are derived from the widths of its
//! weights, its biases and its column embeddings (`bounds`). A linear layer whose
//! accumulator could then reach the field is refused, since no range check of a node
//! bounds a sum computed modulo p.

use std::collections::BTreeMap;

use super::setup::CLIP_BITS;
use super::{Result, TabpfnError};
use crate::model::Params;
use crate::model::tensor::signed_bits;
use crate::poly::log2_ceil;

/// The bounds of a statement, from the widths of the checkpoint's parameters.
#[derive(Clone, Debug)]
pub struct Bounds {
    /// The bits of the widest value of each linear layer's rescale, both sides of
    /// `q · 2^s + r = x · Wᵀ + B`, by site.
    pub linear: BTreeMap<String, u32>,
    /// The bits of the stream after the embedding's addition.
    pub embed: u32,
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
    Ok(Bounds { linear, embed })
}
