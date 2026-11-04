//! The soundness side of hidden weights (M10a; plan, Section 2, *hidden weights*).
//!
//! Under hidden weights the verifier holds the metadata, the tables and a published
//! `com_W` digest, and never the weights. Three things the public statement takes
//! from the checkpoint become claims of the setup:
//!
//! 1. *The widths.* Every committed parameter, the weights and biases of the linear
//!    layers and the column embeddings, has a declared signed width, which the
//!    metadata carries and the digest binds (`declare`). The setup proof shows every
//!    entry of the whole of `com_W` within its width, by a range check per tensor
//!    (`prove_widths`), once per checkpoint;
//! 2. *The bounds.* The unclamped sites of Section 3.8, item 3, and the identity of
//!    every linear layer's rescale hold over the integers because their terms are
//!    bounded. A public verifier bounds them by the widths of the checkpoint's
//!    weights; here they are re-derived from the declared widths (`bounds`). A linear
//!    layer whose accumulator could then reach the field is refused, since no range
//!    check of a node bounds a sum computed modulo p; the embedding's addition of the
//!    column embeddings, the one unclamped site a parameter enters directly, gets its
//!    range check back when the declared width of the embeddings exceeds those of
//!    the other two terms, so that the stream after it stays within the bound of the
//!    public statement;
//! 3. *The tables.* They are public functions of the metadata, committed apart with
//!    the scheme's recomputable variant, which the verifier remakes
//!    (`setup::commit_tables`), so that the hidden commitments hold parameters only.
//!
//! The views proof of M7 stays: it is sound under hidden weights, and it reveals the
//! value of every tensor at one random point, which its zero-knowledge version, at
//! M11, hides. The hiding of the weights rests on the hiding commitment (`whir-zk`)
//! and, for the claims and the sumchecks of the proofs, on M11: at M10a the claims on
//! `com_W` are sent in the clear, as are the views proof's values.

use std::collections::BTreeMap;

use super::setup::{CLIP_BITS, com_w_group, com_w_layouts, param_tensors};
use super::{Result, Settings, TabpfnError};
use crate::gkr::{self, Builder, Committed, Public};
use crate::model::Params;
use crate::model::tensor::signed_bits;
use crate::pcs::Pcs;
use crate::poly::{EF, F, log2_ceil};
use crate::sumcheck::{ProofTranscript, Transcript};

/// The clamp of the embedding's addition, which the graphs restore when the declared
/// width of the column embeddings needs it.
pub const EMBED_ADD: &str = "embed.column:add";

/// The declared width of every committed parameter of `params`: its signed width in
/// the checkpoint, at least `floor`, so that a uniform floor hides the widths of the
/// tensors below it.
pub fn widths(params: &Params, floor: u32) -> BTreeMap<String, u32> {
    let mut out = BTreeMap::new();
    for (site, layer) in &params.layers {
        out.insert(format!("{site}.w"), layer.weight.signed_bits().max(floor));
        if let Some(b) = &layer.bias {
            out.insert(format!("{site}.b"), b.signed_bits().max(floor));
        }
    }
    out.insert(
        "embed.columns".to_string(),
        params.column_embeddings.signed_bits().max(floor),
    );
    out
}

/// `params` under hidden weights, with the declared widths of `widths(params, floor)`.
pub fn declare(params: &Params, floor: u32) -> Params {
    Params {
        hidden: Some(widths(params, floor)),
        ..params.clone()
    }
}

/// The parameter file a verifier of hidden weights holds: the metadata and the
/// tables, every weight, bias and column embedding zero, the name and the hash of the
/// checkpoint cleared, and each layer's `weight_bits` its declared width, so that
/// nothing of the file is the checkpoint's but what the statement makes public.
pub fn without_weights(params: &Params) -> Params {
    let mut out = params.clone();
    out.checkpoint.clear();
    out.checkpoint_sha256.clear();
    for (site, layer) in out.layers.iter_mut() {
        if let Some(w) = params
            .hidden
            .as_ref()
            .and_then(|h| h.get(&format!("{site}.w")))
        {
            layer.weight_bits = *w;
        }
        layer.weight.data.iter_mut().for_each(|x| *x = 0);
        if let Some(b) = &mut layer.bias {
            b.data.iter_mut().for_each(|x| *x = 0);
        }
    }
    out.column_embeddings.data.iter_mut().for_each(|x| *x = 0);
    out
}

/// The widths a parameter may be declared at: a signed range check needs one bit,
/// and the field identities bound every value below `2^63`.
const WIDTHS: std::ops::RangeInclusive<u32> = 1..=62;

/// The declared widths of a statement of hidden weights, each within `WIDTHS`.
fn declared(params: &Params) -> Result<&BTreeMap<String, u32>> {
    let widths = params
        .hidden
        .as_ref()
        .ok_or_else(|| TabpfnError::Statement("a statement of public weights".into()))?;
    if let Some((name, bits)) = widths.iter().find(|(_, b)| !WIDTHS.contains(b)) {
        return Err(TabpfnError::Statement(format!(
            "{name} declared at {bits} bits, outside 1 to 62"
        )));
    }
    Ok(widths)
}

fn width(params: &Params, name: &str) -> Result<u32> {
    declared(params)?
        .get(name)
        .copied()
        .ok_or_else(|| TabpfnError::Statement(format!("no declared width for {name}")))
}

/// The width the bounds take for a committed parameter: its declared width under
/// hidden weights, its width in the checkpoint otherwise, which the verifier of
/// public weights reads off the checkpoint.
fn bound_width(params: &Params, name: &str) -> Result<u32> {
    if params.hidden.is_some() {
        return width(params, name);
    }
    let bits = match name.rsplit_once('.') {
        Some((site, "w")) => params.layers.get(site).map(|l| l.weight.signed_bits()),
        Some((site, "b")) => params
            .layers
            .get(site)
            .and_then(|l| l.bias.as_ref())
            .map(|b| b.signed_bits()),
        _ if name == "embed.columns" => Some(params.column_embeddings.signed_bits()),
        _ => None,
    };
    bits.ok_or_else(|| TabpfnError::Statement(format!("no parameter {name}")))
}

/// The prover's check that the parameters are within their declared widths, and
/// that a width is declared for every committed parameter and for nothing else.
pub fn check_widths(params: &Params) -> Result<()> {
    let declared = declared(params)?;
    let actual = widths(params, 0);
    if declared.keys().ne(actual.keys()) {
        return Err(TabpfnError::Statement(
            "the declared widths are not those of the committed parameters".into(),
        ));
    }
    for (name, &bits) in &actual {
        if bits > declared[name] {
            return Err(TabpfnError::Statement(format!(
                "{name} is of {bits} bits, beyond its declared {}",
                declared[name]
            )));
        }
    }
    Ok(())
}

/// The bounds of a statement, from the declared widths under hidden weights and from
/// the checkpoint's otherwise.
#[derive(Clone, Debug)]
pub struct Bounds {
    /// The bits of the widest value of each linear layer's rescale, both sides of
    /// `q · 2^s + r = x · Wᵀ + B`, by site.
    pub linear: BTreeMap<String, u32>,
    /// The bits of the stream after the embedding's addition, and whether its
    /// range check is restored.
    pub embed: u32,
    pub restore_embed: bool,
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
/// - The embedding's addition `x_f + x_t + c` is of at most
///   `max(clamp_f, clamp_t, w_c) + 2` bits; when `w_c` exceeds both clamps, the
///   range check of the addition is restored to its clamp.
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
    let wc = bound_width(params, "embed.columns")?;
    let restore_embed = wc > cf.max(ct);
    let embed = if restore_embed {
        clamp(EMBED_ADD)?
    } else {
        cf.max(ct).max(wc) + 2
    };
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
        let mut acc = log2_ceil(n_in) as u32 + bound_width(params, &format!("{site}.w"))? + inputs;
        if layer.bias.is_some() {
            acc = acc.max(bound_width(params, &format!("{site}.b"))?) + 1;
        }
        let bits = acc.max(layer.clamp_bits + CLIP_BITS - 2 + layer.shift + 1);
        if bits >= FIELD_BITS {
            return Err(TabpfnError::Statement(format!(
                "{site}: the widths bound its rescale by 2^{bits}, not below the field"
            )));
        }
        linear.insert(site.clone(), bits);
    }
    Ok(Bounds {
        linear,
        embed,
        restore_embed,
    })
}

/// Whether the graphs of `params` restore the range check of the embedding's
/// addition: under hidden weights, when the bounds need it.
pub fn restores_embed(params: &Params) -> Result<bool> {
    if params.hidden.is_none() {
        return Ok(false);
    }
    Ok(bounds(params)?.restore_embed)
}

/// The setup proof of hidden weights: every tensor of the whole of `com_W` within
/// its declared width.
pub type WidthsProofOf<P> = gkr::ProofOf<P>;

/// The graph of the setup proof: every parameter of the whole of `com_W`, read from
/// it, range-checked to its declared width.
pub fn widths_graph(params: &Params, settings: &Settings) -> Result<gkr::Graph> {
    let layouts = com_w_layouts(params)?;
    let mut b = Builder::new(settings.policy.clone(), settings.limb_bits);
    b.scope("proof: widths", "widths");
    for (name, layout) in layouts.iter().filter(|(n, _)| com_w_group(n) != "tables") {
        let x = b.param(name, layout)?;
        b.range_check(x, width(params, name)?, true)?;
    }
    Ok(b.finish(settings.grouping)?)
}

fn transcript<P: Pcs<F, EF>>(pcs: &P, digest: &[u8; 32]) -> ProofTranscript {
    let mut t = pcs.transcript(b"zktfm com_W widths");
    Transcript::<F, EF>::observe_label(&mut t, digest);
    t
}

/// The setup proof of a `com_W` of hidden weights, which its maker publishes with it.
pub fn prove_widths<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &super::setup::Commitments<P>,
) -> Result<WidthsProofOf<P>> {
    check_widths(params)?;
    let graph = widths_graph(params, &Settings::default())?;
    let given = widths_witness(&graph, params)?;
    let witness = gkr::complete(&graph, &given, &mut gkr::CostSheet::default())?;
    prove_widths_witness(pcs, com_w, &graph, &witness)
}

/// The parameters of the whole of `com_W`, the given witness of the setup proof
/// before its limbs and multiplicities.
pub fn widths_witness(graph: &gkr::Graph, params: &Params) -> Result<gkr::Witness> {
    let mut given = gkr::Witness::default();
    super::advice::fill_committed(graph, &mut given, param_tensors(params)?)?;
    Ok(given)
}

/// The setup proof of a complete witness of `widths_graph`, against the whole of
/// `com_W`.
pub fn prove_widths_witness<P: Pcs<F, EF>>(
    pcs: &P,
    com_w: &super::setup::Commitments<P>,
    graph: &gkr::Graph,
    witness: &gkr::Witness,
) -> Result<WidthsProofOf<P>> {
    let known: Vec<&gkr::Known<P>> = com_w.groups()[..1].iter().collect();
    let (proof, _) = gkr::prove_with(
        graph,
        pcs,
        witness,
        &known,
        &[],
        &mut transcript(pcs, &com_w.digest()),
    )?;
    Ok(proof)
}

/// Accept the setup proof of the whole `whole` of a `com_W` of hidden weights under
/// `digest`, which binds the declared widths `params` carries.
pub fn verify_widths<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    whole: &Committed<P::Commitment>,
    digest: &[u8; 32],
    proof: &WidthsProofOf<P>,
) -> Result<()> {
    let graph = widths_graph(params, &Settings::default())?;
    let public = Public {
        groups: vec![whole.clone()],
        values: BTreeMap::new(),
        outputs: BTreeMap::new(),
    };
    gkr::verify(&graph, pcs, &public, proof, &mut transcript(pcs, digest))
        .map_err(|e| TabpfnError::Statement(format!("the widths of com_W: {e}")))
}
