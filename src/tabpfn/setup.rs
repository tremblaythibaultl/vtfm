//! The commitments made outside a query's proof (plan, Sections 2 and 3.5): the
//! parameters and the large tables under `com_W`, once per checkpoint, and the cache
//! of a training set under `com_KV`, once per training set.
//!
//! `com_W` commits to every integer the setup fixes, each as its own tensor in a
//! canonical layout: the pre-shifted weights `(out, in)` and the biases of the 124
//! linear layers, the column embeddings `(group, lane)`, and the value columns of the
//! attention exponential and of GELU over their padded rows, the exponential with
//! the select column of the pairs beyond it (plan, Section 5). The small tables, the
//! powers of two of the LayerNorm and `[0, E)`, are public constants of the
//! arithmetisation which the verifier evaluates itself, in time independent of the
//! model. The tensors are the members of one commitment, opened once per proof, and
//! a graph may read a member under other axis names of the same real positions. The digest of `com_W` binds the
//! configuration, the metadata the graphs are built from (the shifts, the calibrated
//! clamps, the formats and the table sizes) and every name, layout and commitment,
//! and is what a verifier which trusts the checkpoint holds.
//!
//! `com_KV` is one tensor `(kv, block, column, key, dim)`: the head-0 keys (kv = 0)
//! and values (kv = 1) of every block, `(N, C, D)` each in the export. The last block
//! caches the target column only, which this layout stores at the column `C − 1` it
//! has in the other blocks, the other columns of that block being zero. A query reads
//! a block's keys or values as the slice at an index of `kv` and `block`, a claim on
//! which is a claim on the cache at a point with Boolean coordinates on those axes.

use std::collections::BTreeMap;

use crate::hash::ByteHash;
use p3_symmetric::CryptographicHasher;

use super::{Result, TabpfnError};
use crate::gkr::{Committed, Known};
use crate::logup::Table;
use crate::model::{IntTensor, Params};
use crate::pcs::{Member, Opened, Pcs};
use crate::poly::{EF, F, Layout, Tensor, log2_ceil};
use crate::sumcheck::{Claim, Transcript};

/// The smallest and largest even exponents of a LayerNorm variance: `ε = 168` bounds
/// it below by `2^7`, i.e. `s ≥ −16` with a mantissa of 24 bits, and the range check
/// of the variance to `VARIANCE_BITS` bounds it above.
pub const S_MIN: i32 = -16;
/// The calibrated width of the LayerNorm variance (plan, Section 5), and the largest
/// even exponent it allows with a mantissa of 24 bits.
pub const VARIANCE_BITS: u32 = 36;
pub const S_MAX: i32 = 12;

/// The attention exponential: `T[j]` at index `j < 2^16`, the trailing 0 at `2^16`,
/// and the select column, 1 at the trailing row only, so that a looked-up select is
/// a bit and is 1 exactly when the index is past the table.
pub fn exp_table(params: &Params) -> Result<Table<F>> {
    let e = &params.exp_body;
    let beyond: Vec<i64> = (0..e.len()).map(|j| i64::from(j + 1 == e.len())).collect();
    Ok(Table::new(
        "exp",
        e.len(),
        0,
        &[("e", e), ("beyond", &beyond)],
    )?)
}

/// GELU on `[−bound, bound)`, indexed by the input.
pub fn gelu_table(params: &Params) -> Result<Table<F>> {
    let bound = params
        .tables
        .gelu
        .bound
        .ok_or_else(|| TabpfnError::Statement("a GELU table without a bound".into()))?;
    Ok(Table::new(
        "gelu",
        params.gelu.len(),
        -bound,
        &[("y", &params.gelu)],
    )?)
}

/// The powers of two of the LayerNorm, one row per even exponent `s` in
/// `[S_MIN, S_MAX]`, indexed by `s / 2`: `2^a` and `2^c` with `a = max(−s, 0)` and
/// `c = max(s, 0)`, and the factor `2^((S_MAX − s) / 2)` of the output relation.
pub fn lnpow_table() -> Result<Table<F>> {
    let rows = ((S_MAX - S_MIN) / 2 + 1) as usize;
    let s_of = |j: usize| S_MIN + 2 * j as i32;
    let pa: Vec<i64> = (0..rows).map(|j| 1i64 << (-s_of(j)).max(0)).collect();
    let pc: Vec<i64> = (0..rows).map(|j| 1i64 << s_of(j).max(0)).collect();
    let pf: Vec<i64> = (0..rows).map(|j| 1i64 << ((S_MAX - s_of(j)) / 2)).collect();
    Ok(Table::new(
        "lnpow",
        rows,
        (S_MIN / 2) as i64,
        &[("pa", &pa), ("pc", &pc), ("pf", &pf)],
    )?)
}

/// The remainders of the LayerNorm divisions, `[0, E)`.
pub fn lnrem_table(params: &Params) -> Table<F> {
    Table::interval("lnrem", params.layernorm.width)
}

/// The signed bits of the high part `u` of a quotient under a proven clamp
/// (`arith::Arith::saturate`), i.e. how far beyond its clamp a value can be clamped:
/// `2^(CLIP_BITS − 1)` times the range of the clamp.
pub const CLIP_BITS: u32 = 10;

/// The selectors of a proven clamp: the rows `(u, [u ≥ 1], [u ≤ −2])` for `u` in the
/// signed range of `CLIP_BITS` bits, i.e. whether a quotient of high part `u` lies
/// above, within or below its clamp.
pub fn clip_table() -> Result<Table<F>> {
    let half = 1i64 << (CLIP_BITS - 1);
    let hi: Vec<i64> = (-half..half).map(|u| i64::from(u >= 1)).collect();
    let lo: Vec<i64> = (-half..half).map(|u| i64::from(u <= -2)).collect();
    Ok(Table::new(
        "clip",
        1 << CLIP_BITS,
        -half,
        &[("hi", &hi), ("lo", &lo)],
    )?)
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    ByteHash.hash_iter_slices([bytes])
}

/// The members of a commitment to tensors of the given layouts, in name order.
pub fn members(layouts: &BTreeMap<String, Layout>) -> Vec<(String, Member)> {
    layouts
        .iter()
        .map(|(n, l)| (n.clone(), Member::new(l.clone(), true)))
        .collect()
}

/// The digest of commitments under a label: the label, then for every commitment its
/// members, each a name, a layout and whether it is zero-padded, and the commitment,
/// each field prefixed by its length so that no two lists of fields share an encoding.
pub fn digest_of<C: serde::Serialize>(label: &str, groups: &[Committed<C>]) -> Result<[u8; 32]> {
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    field(label.as_bytes());
    field(&(groups.len() as u64).to_le_bytes());
    for g in groups {
        field(&(g.members.len() as u64).to_le_bytes());
        for (name, m) in &g.members {
            field(name.as_bytes());
            field(m.layout.describe().as_bytes());
            field(&[u8::from(m.zero_padded)]);
        }
        field(
            &serde_json::to_vec(&g.commitment)
                .map_err(|e| TabpfnError::Statement(e.to_string()))?,
        );
    }
    Ok(digest(&bytes))
}

/// What the digest of a published commitment binds of its scheme under masks (M11):
/// its description, with the openings it is laid out for; nothing for a plain one,
/// whose digests stay those of M10a. `com_W`'s digest binds the description always.
pub fn masked_scheme<P: Pcs<F, EF>>(pcs: &P) -> String {
    if pcs.masked() {
        pcs.describe()
    } else {
        String::new()
    }
}

/// A label with the scheme of `masked_scheme`.
pub fn with_scheme(label: &str, scheme: &str) -> String {
    if scheme.is_empty() {
        label.to_string()
    } else {
        format!("{label}\n{scheme}")
    }
}

/// Commitments made once, with what the prover keeps to open them: one commitment
/// to every tensor, or one per tensor.
pub struct Commitments<P: Pcs<F, EF>> {
    pub(crate) groups: Vec<Known<P>>,
    /// The digest of the label, which for `com_W` holds the configuration and the
    /// metadata the graphs are built from, and of every commitment and its members.
    pub(crate) digest: [u8; 32],
    /// The commitments a query opens, the first: one, or two under hidden weights.
    pub(crate) whole: usize,
}

impl<P: Pcs<F, EF>> Commitments<P> {
    /// One commitment to the tensors under a label, the tensors kept by the caller.
    /// Under masks the label holds the scheme, in the digest and in the tag, so that
    /// commitments for different openings draw unrelated tails.
    pub fn of(pcs: &P, label: &str, tensors: &BTreeMap<String, Tensor<F>>) -> Result<Self> {
        let label = &with_scheme(label, &masked_scheme(pcs));
        let named: Vec<(&str, &Tensor<F>)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        Self::from_groups(
            label,
            vec![Known::commit_tagged(pcs, label, &named).map_err(gkr_pcs)?],
        )
    }

    /// For the tests only: a digest with no commitment behind it, for a statement
    /// which binds a digest alone.
    #[doc(hidden)]
    pub fn placeholder(digest: [u8; 32]) -> Self {
        Self {
            groups: Vec::new(),
            digest,
            whole: 1,
        }
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn groups(&self) -> &[Known<P>] {
        &self.groups
    }

    /// One commitment per group of tensors, the groups in order; crate-private, so
    /// that a `com_W` of two views is made by `commit_params` alone.
    pub(crate) fn grouped(
        pcs: &P,
        label: &str,
        groups: &[BTreeMap<String, Tensor<F>>],
    ) -> Result<Self> {
        let known = groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let named: Vec<(&str, &Tensor<F>)> =
                    g.iter().map(|(n, t)| (n.as_str(), t)).collect();
                Known::commit_tagged(pcs, &format!("{label}\ngroup {i}"), &named).map_err(gkr_pcs)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_groups(label, known)
    }

    /// One commitment per tensor, for tensors which proofs open apart, e.g. the
    /// boundaries of a cut, each read by one or two chunks.
    pub fn apart(pcs: &P, label: &str, tensors: &BTreeMap<String, Tensor<F>>) -> Result<Self> {
        let label = &with_scheme(label, &masked_scheme(pcs));
        let groups = tensors
            .iter()
            .map(|(n, t)| {
                Known::commit_tagged(pcs, &format!("{label}\n{n}"), &[(n.as_str(), t)])
                    .map_err(gkr_pcs)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_groups(label, groups)
    }

    fn from_groups(label: &str, groups: Vec<Known<P>>) -> Result<Self> {
        let committed: Vec<Committed<P::Commitment>> =
            groups.iter().map(|g| g.committed.clone()).collect();
        let digest = digest_of(label, &committed)?;
        Ok(Self {
            groups,
            digest,
            whole: 1,
        })
    }

    /// The commitments alone, which a verifier is given.
    pub fn committed(&self) -> Vec<Committed<P::Commitment>> {
        self.groups.iter().map(|g| g.committed.clone()).collect()
    }

    /// The commitment of a single commitment, e.g. `com_KV`.
    pub fn commitment(&self) -> &P::Commitment {
        &self.groups[0].committed.commitment
    }

    /// Every commitment, in order, e.g. those of `com_W`.
    pub fn commitments(&self) -> Vec<P::Commitment> {
        self.groups
            .iter()
            .map(|g| g.committed.commitment.clone())
            .collect()
    }

    /// The commitment of every tensor committed apart, by name.
    pub fn by_name(&self) -> BTreeMap<String, P::Commitment> {
        self.groups
            .iter()
            .flat_map(|g| {
                g.committed
                    .names()
                    .map(|n| (n.to_string(), g.committed.commitment.clone()))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The layout of every committed tensor, by name.
    pub fn layouts(&self) -> BTreeMap<String, Layout> {
        self.groups
            .iter()
            .flat_map(|g| g.committed.members.iter())
            .map(|(n, m)| (n.clone(), m.layout.clone()))
            .collect()
    }

    /// The layout of every tensor of `com_W`'s whole, its first commitment.
    fn whole_layouts(&self) -> BTreeMap<String, Layout> {
        self.groups[0]
            .committed
            .members
            .iter()
            .map(|(n, m)| (n.clone(), m.layout.clone()))
            .collect()
    }

    pub fn known(&self) -> Vec<&Known<P>> {
        self.groups.iter().collect()
    }

    /// The commitments of `com_W` a query opens.
    pub fn whole(&self) -> &[Known<P>] {
        &self.groups[..self.whole]
    }

    pub fn hex_digest(&self) -> String {
        self.digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn gkr_pcs(e: crate::pcs::PcsError) -> TabpfnError {
    TabpfnError::Gkr(e.into())
}

/// What the graph of a query reads from the parameter file besides the committed
/// tensors: the architecture, the formats, the LayerNorm constants, the table sizes
/// and shifts, the calibrated clamp of every site and the shift, the shapes and the
/// output format of every linear layer. `com_W` binds it, so that a verifier which
/// holds the digest also holds the statement's shifts and widths, which the
/// configuration hash does not cover: the clamps are calibrated after it.
pub fn metadata(params: &Params) -> String {
    let (a, f, l, t) = (
        &params.arch,
        &params.formats,
        &params.layernorm,
        &params.tables,
    );
    let mut out = format!(
        "arch E={} H={} D={} L={} X={} n_out={} fpg={} groups={}\n",
        a.E, a.H, a.D, a.L, a.X, a.n_out, a.features_per_group, a.max_groups
    );
    out.push_str(&format!(
        "formats stream={} scores={} attn_out={} exp_out={} prob={} score_shift={} attend_shift={} rounding={} qk={:?} deferred={}\n",
        f.stream_frac_bits,
        f.score_frac_bits,
        f.attn_out_frac_bits,
        f.exp_out_frac_bits,
        f.prob_frac_bits,
        f.score_shift,
        f.attend_shift,
        f.rounding,
        f.qk_frac_bits,
        f.deferred_division
    ));
    out.push_str(&format!(
        "layernorm width={} eps={} mantissa={} rsqrt={} {}\n",
        l.width, l.eps_int, l.mantissa_bits, l.rsqrt_bits, l.rsqrt
    ));
    for (name, m) in [
        ("exp_body", &t.exp_body),
        ("exp_head", &t.exp_head),
        ("gelu", &t.gelu),
    ] {
        out.push_str(&format!(
            "table {name} size={} bound={:?} shift={}\n",
            m.size, m.bound, m.shift
        ));
    }
    for (site, layer) in &params.layers {
        // Under hidden weights the width of the weights is the declared one, which the
        // lines `width` below also bind; the checkpoint's is not published.
        let weight_bits = match &params.hidden {
            Some(widths) => widths.get(&format!("{site}.w")).copied().unwrap_or(0),
            None => layer.weight_bits,
        };
        out.push_str(&format!(
            "layer {site} {:?} shift={} weight_bits={} clamp={} out_frac={} bias={}\n",
            layer.weight.shape,
            layer.shift,
            weight_bits,
            layer.clamp_bits,
            layer.out_frac_bits,
            layer.bias.is_some()
        ));
    }
    for (key, bits) in &params.clamp_bits {
        out.push_str(&format!("clamp {key}={bits}\n"));
    }
    // Under hidden weights (M10a), the declared widths are the statement's: the setup
    // proves every parameter within its width, and the bounds of the unclamped sites
    // are derived from them.
    if let Some(widths) = &params.hidden {
        out.push_str("hidden weights\n");
        for (name, bits) in widths {
            out.push_str(&format!("width {name}={bits}\n"));
        }
    }
    // The part of a TACO checkpoint (T2): its predictor has the configuration and the
    // configuration hash of TabPFN v2, and the checkpoint is what tells them apart.
    if let Some(t) = &params.taco {
        out.push_str(&format!(
            "taco part={} checkpoint={} sha256={}\n",
            t.part, t.checkpoint, t.checkpoint_sha256
        ));
    }
    out
}

/// The label of `com_W`: the configuration, the scheme of the commitment with its
/// parameters, and the metadata.
fn params_label(params: &Params, scheme: &str) -> String {
    format!(
        "com_W {} {}\n{scheme}\n{}",
        params.config_name,
        params.config_hash,
        metadata(params)
    )
}

/// The layouts of the tensors under `com_W`, from the metadata alone.
pub fn com_w_layouts(params: &Params) -> Result<BTreeMap<String, Layout>> {
    let mut out = BTreeMap::new();
    for (site, layer) in &params.layers {
        let (n_out, n_in) = (layer.weight.shape[0], layer.weight.shape[1]);
        out.insert(
            format!("{site}.w"),
            Layout::new(&[("out", n_out), ("in", n_in)])?,
        );
        if layer.bias.is_some() {
            out.insert(format!("{site}.b"), Layout::new(&[("out", n_out)])?);
        }
    }
    let a = &params.arch;
    out.insert(
        "embed.columns".to_string(),
        Layout::new(&[("group", a.max_groups), ("lane", a.E)])?,
    );
    let rows = |size: usize| Layout::new(&[("row", 1usize << log2_ceil(size))]);
    let (exp, gelu) = (params.tables.exp_body.size + 1, params.tables.gelu.size);
    out.insert("exp/e".to_string(), rows(exp)?);
    out.insert("exp/beyond".to_string(), rows(exp)?);
    out.insert("gelu/y".to_string(), rows(gelu)?);
    Ok(out)
}

/// `com_W` as the verifier holds it: its commitment and the members the metadata
/// gives.
pub fn com_w_committed<C: Clone>(params: &Params, commitments: &[C]) -> Result<Vec<Committed<C>>> {
    let groups = com_w_groups_of(params, &com_w_layouts(params)?);
    if groups.len() != commitments.len() {
        return Err(TabpfnError::Statement(format!(
            "{} commitments for the {} of com_W",
            commitments.len(),
            groups.len()
        )));
    }
    Ok(groups
        .iter()
        .zip(commitments)
        .map(|(layouts, c)| Committed {
            commitment: c.clone(),
            members: members(layouts),
        })
        .collect())
}

/// The digest of `com_W` from its commitments and the parameter file's metadata,
/// which a verifier compares with the digest it trusts.
pub fn com_w_digest<C: serde::Serialize + Clone>(
    scheme: &str,
    params: &Params,
    commitments: &[C],
) -> Result<[u8; 32]> {
    digest_of(
        &params_label(params, scheme),
        &com_w_committed(params, commitments)?,
    )
}

/// The part of `com_W` a tensor is in: its block's, the embedding's, the head's or
/// the large tables', so that a chunk of phase A opens the parts it reads, those of
/// its block and of the tables.
pub fn com_w_group(name: &str) -> String {
    if name.contains('/') {
        "tables".into()
    } else {
        name.split('.').next().unwrap_or(name).to_string()
    }
}

/// The tensors of the commitments of `com_W`, in their order: every tensor, which a
/// query opens at once, then the parts, which the chunks of phase A open. Both are
/// commitments to the public parameters, and the digest binds both.
pub fn com_w_groups<T: Clone>(tensors: &BTreeMap<String, T>) -> Vec<BTreeMap<String, T>> {
    let mut parts: BTreeMap<String, BTreeMap<String, T>> = BTreeMap::new();
    for (name, t) in tensors {
        parts
            .entry(com_w_group(name))
            .or_default()
            .insert(name.clone(), t.clone());
    }
    std::iter::once(tensors.clone())
        .chain(parts.into_values())
        .collect()
}

/// The tensors of the commitments of `com_W` under the statement of `params`: those
/// of `com_w_groups` for public weights. Under hidden weights (M10a) the whole holds
/// the parameters alone, and the tables are a commitment of their own, second, which
/// the verifier recomputes: the whole, the tables, then the other parts.
fn com_w_groups_of<T: Clone>(
    params: &Params,
    tensors: &BTreeMap<String, T>,
) -> Vec<BTreeMap<String, T>> {
    if params.hidden.is_none() {
        return com_w_groups(tensors);
    }
    let (tables, weights): (BTreeMap<String, T>, BTreeMap<String, T>) = tensors
        .iter()
        .map(|(n, t)| (n.clone(), t.clone()))
        .partition(|(n, _)| com_w_group(n) == "tables");
    let parts = com_w_groups(&weights);
    std::iter::once(weights)
        .chain(std::iter::once(tables))
        .chain(parts.into_iter().skip(1))
        .collect()
}

/// The commitments of `com_W` a query opens: the whole, and under hidden weights the
/// tables too.
pub fn com_w_whole<'a, T>(params: &Params, groups: &'a [T]) -> &'a [T] {
    &groups[..if params.hidden.is_some() { 2 } else { 1 }]
}

/// The commitments of `com_W` whose consistency the views proof shows: every one but
/// the tables under hidden weights, which the verifier recomputes.
fn com_w_views<'a, T>(params: &Params, groups: &'a [T]) -> Vec<&'a T> {
    groups
        .iter()
        .enumerate()
        .filter(|&(i, _)| params.hidden.is_none() || i != 1)
        .map(|(_, g)| g)
        .collect()
}

/// The commitments of `com_W` which the chunks of phase A open, the parts.
pub fn com_w_parts<T>(groups: &[T]) -> &[T] {
    &groups[1..]
}

/// The layout of the cache of `n` training rows on `columns` columns.
pub fn cache_layout(params: &Params, n: usize, columns: usize) -> Result<Layout> {
    let a = &params.arch;
    Ok(Layout::new(&[
        ("kv", 2),
        ("block", a.L),
        ("column", columns),
        ("key", n),
        ("dim", a.D),
    ])?)
}

/// `com_KV` as the verifier holds it, for `n` training rows on `columns` columns.
pub fn com_kv_committed<C: Clone>(
    params: &Params,
    n: usize,
    columns: usize,
    commitment: &C,
) -> Result<Committed<C>> {
    Ok(Committed {
        commitment: commitment.clone(),
        members: members(&[("cache".to_string(), cache_layout(params, n, columns)?)].into()),
    })
}

/// The digest of `com_KV`, which binds the sizes of the cache with its commitment,
/// and under masks the scheme (`masked_scheme`).
pub fn com_kv_digest<C: serde::Serialize + Clone>(
    scheme: &str,
    params: &Params,
    n: usize,
    columns: usize,
    commitment: &C,
) -> Result<[u8; 32]> {
    digest_of(
        &with_scheme("com_KV", scheme),
        &[com_kv_committed(params, n, columns, commitment)?],
    )
}

/// The tensors under `com_W`, by the names the graphs read them under.
pub fn param_tensors(params: &Params) -> Result<BTreeMap<String, Tensor<F>>> {
    let mut out = BTreeMap::new();
    for (site, layer) in &params.layers {
        out.insert(
            format!("{site}.w"),
            Tensor::<F>::from_int(&["out", "in"], &layer.weight)?,
        );
        if let Some(b) = &layer.bias {
            out.insert(format!("{site}.b"), Tensor::<F>::from_int(&["out"], b)?);
        }
    }
    out.insert(
        "embed.columns".to_string(),
        Tensor::<F>::from_int(&["group", "lane"], &params.column_embeddings)?,
    );
    out.extend(table_tensors(params)?);
    Ok(out)
}

/// The value columns of the large tables, by the names `com_W` commits them under.
fn table_tensors(params: &Params) -> Result<BTreeMap<String, Tensor<F>>> {
    let mut out = BTreeMap::new();
    for table in [exp_table(params)?, gelu_table(params)?] {
        for (c, name) in table.shape().column_names().into_iter().enumerate() {
            out.insert(name, table.column_tensor(c));
        }
    }
    Ok(out)
}

/// `com_W`: every parameter and the value columns of the large tables.
pub fn commit_params<P: Pcs<F, EF>>(pcs: &P, params: &Params) -> Result<Commitments<P>> {
    if params.hidden.is_some() {
        super::hidden::check_widths(params)?;
    }
    commit_params_as_given(pcs, params)
}

/// For the tests only: `commit_params` without the prover's check of the declared
/// widths of hidden weights, for a setup which declares widths its parameters exceed.
#[doc(hidden)]
pub fn commit_params_as_given<P: Pcs<F, EF>>(pcs: &P, params: &Params) -> Result<Commitments<P>> {
    let tensors = param_tensors(params)?;
    let label = params_label(params, &pcs.describe());
    let com_w = if params.hidden.is_some() {
        // The tables under the scheme's recomputable variant, the rest hidden.
        let public = recomputable(pcs)?;
        let groups = com_w_groups_of(params, &tensors);
        let known = groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let named: Vec<(&str, &Tensor<F>)> =
                    g.iter().map(|(n, t)| (n.as_str(), t)).collect();
                let tag = format!("{label}\ngroup {i}");
                if i == 1 {
                    Known::commit_tagged(&public, TABLES_TAG, &named).map_err(gkr_pcs)
                } else {
                    Known::commit_tagged(pcs, &tag, &named).map_err(gkr_pcs)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Commitments {
            whole: 2,
            ..Commitments::from_groups(&label, known)?
        }
    } else {
        Commitments::grouped(pcs, &label, &com_w_groups(&tensors))?
    };
    // What the verifier recomputes from the metadata alone.
    let layouts = com_w_layouts(params)?;
    if com_w.whole_layouts() != layouts && (params.hidden.is_none() || com_w.layouts() != layouts) {
        return Err(TabpfnError::Statement(
            "the tensors of com_W and the layouts of its metadata differ".into(),
        ));
    }
    Ok(com_w)
}

/// The tag of the commitment of the tables under hidden weights, which the verifier
/// remakes.
const TABLES_TAG: &str = "com_W tables";

/// The recomputable variant of a scheme, which hidden weights need for the tables.
fn recomputable<P: Pcs<F, EF>>(pcs: &P) -> Result<P> {
    pcs.recomputable().ok_or_else(|| {
        TabpfnError::Statement(format!(
            "{} has no recomputable commitment for the tables of hidden weights",
            pcs.name()
        ))
    })
}

/// The commitment of the tables under hidden weights, which a verifier remakes from
/// the parameter file's tables.
pub fn commit_tables<P: Pcs<F, EF>>(pcs: &P, params: &Params) -> Result<P::Commitment> {
    let tables = table_tensors(params)?;
    let named: Vec<(&str, &Tensor<F>)> = tables.iter().map(|(n, t)| (n.as_str(), t)).collect();
    Ok(
        Known::commit_tagged(&recomputable(pcs)?, TABLES_TAG, &named)
            .map_err(gkr_pcs)?
            .committed
            .commitment,
    )
}

/// The cache as one tensor `(kv, block, column, key, dim)`, the last block's single
/// column at `C − 1`.
pub fn cache_tensor(keys: &[IntTensor], values: &[IntTensor], columns: usize) -> Result<Tensor<F>> {
    let blocks = keys.len();
    if values.len() != blocks || blocks == 0 {
        return Err(TabpfnError::Statement(format!(
            "a cache of {blocks} key and {} value blocks",
            values.len()
        )));
    }
    let (n, d) = (keys[0].shape[0], keys[0].shape[2]);
    let mut data = vec![0i64; 2 * blocks * columns * n * d];
    for (kv, part) in [keys, values].iter().enumerate() {
        for (i, t) in part.iter().enumerate() {
            let cols = t.shape[1];
            if t.shape != [n, cols, d] || !(cols == columns || (cols == 1 && i + 1 == blocks)) {
                return Err(TabpfnError::Statement(format!(
                    "cache block {i} of shape {:?} for {columns} columns",
                    t.shape
                )));
            }
            for key in 0..n {
                for c in 0..cols {
                    let col = if cols == 1 { columns - 1 } else { c };
                    let src = (key * cols + c) * d;
                    let dst = (((kv * blocks + i) * columns + col) * n + key) * d;
                    data[dst..dst + d].copy_from_slice(&t.data[src..src + d]);
                }
            }
        }
    }
    let cache = IntTensor::new(vec![2, blocks, columns, n, d], data);
    Ok(Tensor::<F>::from_int(
        &["kv", "block", "column", "key", "dim"],
        &cache,
    )?)
}

/// `com_KV`: the cache, under the name the query graph reads it under.
pub fn commit_cache<P: Pcs<F, EF>>(pcs: &P, cache: Tensor<F>) -> Result<Commitments<P>> {
    Commitments::of(pcs, "com_KV", &[("cache".to_string(), cache)].into())
}

/// `com_W` as a verifier trusts it: its commitments and its digest, for one of two
/// reasons. Either the verifier committed the checkpoint itself (`of`), or it was
/// given the commitments with the proof that the whole and the parts commit to the
/// same tensors (`verified`). The two views are separate commitments, which the
/// digest binds but does not relate: without that proof, a digest could hold the
/// whole of one checkpoint and the parts of another, so that a query and the
/// offline phase would prove against different weights.
#[derive(Clone, Debug)]
pub struct ComW<C> {
    commitments: Vec<C>,
    digest: [u8; 32],
}

impl<C: Clone + serde::Serialize> ComW<C> {
    /// `com_W` as `commit_params` made it from the checkpoint: outside this crate
    /// nothing else makes a `com_W` of several commitments.
    pub fn of<P: Pcs<F, EF, Commitment = C>>(com_w: &Commitments<P>) -> Self {
        Self {
            commitments: com_w.commitments(),
            digest: com_w.digest,
        }
    }

    /// Published commitments of `com_W`, accepted when their digest is `digest` and
    /// their views proof verifies.
    pub fn verified<P: Pcs<F, EF, Commitment = C>>(
        pcs: &P,
        params: &Params,
        commitments: Vec<C>,
        digest: [u8; 32],
        proof: &ViewsProof<C, P::Opening>,
    ) -> Result<Self> {
        if params.hidden.is_some() {
            return Err(TabpfnError::Statement(
                "a com_W of hidden weights is accepted with its setup proof".into(),
            ));
        }
        if com_w_digest(&pcs.describe(), params, &commitments)? != digest {
            return Err(TabpfnError::Statement(
                "the commitments of com_W are not those of its digest".into(),
            ));
        }
        verify_views_of(pcs, &com_w_committed(params, &commitments)?, &digest, proof)?;
        Ok(Self {
            commitments,
            digest,
        })
    }

    /// Published commitments of a `com_W` of hidden weights (M10a), accepted when
    /// their digest is `digest`, which binds the declared widths; the commitment of
    /// the tables is the one the verifier remakes from the parameter file; the views
    /// proof of the other commitments verifies; and the setup proof shows every
    /// parameter of the whole within its declared width. The verifier reads the
    /// metadata and the tables of `params`, never its weights.
    pub fn verified_hidden<P: Pcs<F, EF, Commitment = C>>(
        pcs: &P,
        params: &Params,
        commitments: Vec<C>,
        digest: [u8; 32],
        views: &ViewsProof<C, P::Opening>,
        widths: &super::hidden::WidthsProofOf<P>,
    ) -> Result<Self>
    where
        C: PartialEq,
    {
        if params.hidden.is_none() {
            return Err(TabpfnError::Statement(
                "a setup proof of widths for public weights".into(),
            ));
        }
        if com_w_digest(&pcs.describe(), params, &commitments)? != digest {
            return Err(TabpfnError::Statement(
                "the commitments of com_W are not those of its digest".into(),
            ));
        }
        if commitments.get(1) != Some(&commit_tables(pcs, params)?) {
            return Err(TabpfnError::Statement(
                "the commitment of the tables is not the one of the parameter file".into(),
            ));
        }
        let groups = com_w_committed(params, &commitments)?;
        let viewed: Vec<Committed<C>> = com_w_views(params, &groups).into_iter().cloned().collect();
        verify_views_of(pcs, &viewed, &digest, views)?;
        super::hidden::verify_widths(pcs, params, &groups[0], &digest, widths)?;
        Ok(Self {
            commitments,
            digest,
        })
    }

    /// For the tests only: commitments taken without any check of `verified` or
    /// `verified_hidden` (the digest, the remade tables, the views and widths proofs),
    /// e.g. a statement which a test makes up and no proof reaches.
    #[doc(hidden)]
    pub fn assume_consistent(commitments: Vec<C>, digest: [u8; 32]) -> Self {
        Self {
            commitments,
            digest,
        }
    }
}

impl<C> ComW<C> {
    pub fn commitments(&self) -> &[C] {
        &self.commitments
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
}

/// The proof that the views of `com_W` commit to the same tensors: the value of
/// every tensor at a point which the digest draws, and one opening of the whole and
/// one of each part at those points and values. Under unique decoding a commitment
/// is to one polynomial per tensor, so that two views of different tensors agree at
/// the point of a tensor with probability at most its variables over 2^128.
///
/// Under masks (M11) the values are not sent: the proof is that the differences
/// `whole_t(ρ_t) − part_t(ρ_t)` are zero, relations which the end of a masked proof
/// proves (`zk::finish`) over the views and a commitment of pads of its own, which
/// opens each stack once at a point the masks hide.
#[derive(Clone, Debug)]
pub struct ViewsProof<C, O> {
    pub values: Vec<EF>,
    pub openings: Vec<O>,
    /// Under masks: the commitment to the pads and the end.
    pub masked: Option<(C, crate::zk::finish::Finish<C, O>)>,
}

/// The points of the views proof, one per tensor of the whole, drawn after the
/// digest and the commitments.
fn views_points<P: Pcs<F, EF>, T: Transcript<F, EF>>(
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    digest: &[u8; 32],
    t: &mut T,
) -> Vec<Vec<EF>> {
    t.observe_label(digest);
    t.observe_label(pcs.describe().as_bytes());
    for g in groups {
        pcs.observe(&g.commitment, t);
    }
    groups[0]
        .members
        .iter()
        .map(|(_, m)| t.sample_exts(m.layout.num_variables()))
        .collect()
}

/// The claims of the views proof on one commitment of `com_W`, those on its
/// members, or nothing when a member is not in the whole.
fn views_claims<C>(
    group: &Committed<C>,
    whole: &[(String, Member)],
    points: &[Vec<EF>],
    values: &[EF],
) -> Result<Vec<(usize, Claim<EF>)>> {
    group
        .members
        .iter()
        .enumerate()
        .map(|(j, (name, m))| {
            let k = whole
                .iter()
                .position(|(n, w)| n == name && w == m)
                .ok_or_else(|| {
                    TabpfnError::Statement(format!("{name} is in a part and not in the whole"))
                })?;
            Ok((j, Claim::new(name, points[k].clone(), values[k])))
        })
        .collect()
}

/// The views proof of a `com_W` of the tensors `tensors`, which its maker publishes
/// with it.
#[cfg(test)]
pub(crate) fn prove_views_of<P: Pcs<F, EF>>(
    pcs: &P,
    com_w: &Commitments<P>,
    tensors: &BTreeMap<String, Tensor<F>>,
) -> Result<ViewsProof<P::Commitment, P::Opening>> {
    let known: Vec<&Known<P>> = com_w.groups.iter().collect();
    prove_views_on(pcs, &com_w.committed(), &known, &com_w.digest, tensors)
}

/// The views proof of the commitments `groups`, whose prover data is `known`.
fn prove_views_on<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    known: &[&Known<P>],
    digest: &[u8; 32],
    tensors: &BTreeMap<String, Tensor<F>>,
) -> Result<ViewsProof<P::Commitment, P::Opening>> {
    let mut t = pcs.transcript(b"zktfm com_W views");
    let points = views_points(pcs, groups, digest, &mut t);
    if pcs.masked() {
        return prove_views_masked(pcs, groups, known, &points, &mut t);
    }
    let whole = &groups[0].members;
    let values: Vec<EF> = whole
        .iter()
        .zip(&points)
        .map(|((name, _), p)| tensors[name].eval(p))
        .collect();
    t.observe_exts(&values);
    let mut openings = Vec::with_capacity(groups.len());
    for (g, known) in groups.iter().zip(known) {
        let claims = views_claims(g, whole, &points, &values)?;
        let opened: Vec<Opened<'_, F, EF>> = claims
            .iter()
            .map(|(j, c)| Opened {
                member: *j,
                claim: c,
                tensor: &tensors[&g.members[*j].0],
            })
            .collect();
        openings.push(
            pcs.open(&known.data, &g.member_layouts(), &opened, &mut t)
                .map_err(|e| TabpfnError::Gkr(e.into()))?,
        );
    }
    Ok(ViewsProof {
        values,
        openings,
        masked: None,
    })
}

/// The relations of the masked views proof: every tensor of the whole minus its
/// part at its point.
fn views_book<C>(groups: &[Committed<C>], points: &[Vec<EF>]) -> Result<crate::zk::Book> {
    use crate::zk::{Book, On};
    let whole = &groups[0].members;
    let mut book = Book::default();
    for (g, group) in groups.iter().enumerate().skip(1) {
        for (j, (name, m)) in group.members.iter().enumerate() {
            let k = whole
                .iter()
                .position(|(n, w)| n == name && w == m)
                .ok_or_else(|| {
                    TabpfnError::Statement(format!("{name} is in a part and not in the whole"))
                })?;
            let a = book.open(On::Group(0, k), points[k].clone());
            let b = book.open(On::Group(g, j), points[k].clone());
            book.zero(&a - &b);
        }
    }
    Ok(book)
}

/// The commitments of the masked views proof: the views, published, and its own of
/// the pads and the masks of the hidden sums, whose members `hidden_members` gives.
type ViewsComs<'a, P> = (Vec<crate::zk::finish::Com<'a, P>>, Member, usize, usize);

fn views_coms<'a, P: Pcs<F, EF>>(
    pcs: &P,
    groups: &'a [Committed<P::Commitment>],
    known: Option<&[&'a Known<P>]>,
    book: &crate::zk::Book,
) -> Result<ViewsComs<'a, P>> {
    use crate::pcs::Role;
    use crate::zk::finish::{self, Com};
    let layouts: Vec<(Vec<Member>, Role)> = groups
        .iter()
        .map(|g| (g.member_layouts(), Role::Published))
        .collect();
    let refs: Vec<(&[Member], Role)> = layouts.iter().map(|(m, r)| (&m[..], *r)).collect();
    let (member, splits, masks_at) =
        finish::hidden_member(pcs, &refs, &[], 0, book).map_err(TabpfnError::Statement)?;
    let coms = groups
        .iter()
        .enumerate()
        .map(|(i, g)| Com {
            commitment: &g.commitment,
            members: g.member_layouts(),
            role: Role::Published,
            data: known.map(|k| &k[i].data),
        })
        .collect();
    Ok((coms, member, splits, masks_at))
}

/// The views proof under masks: the relations of `views_book`, proven over the views
/// and a commitment of pads and masks, which the transcript binds after the points.
fn prove_views_masked<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    known: &[&Known<P>],
    points: &[Vec<EF>],
    t: &mut crate::sumcheck::ProofTranscript,
) -> Result<ViewsProof<P::Commitment, P::Opening>> {
    use crate::pcs::Role;
    use crate::zk::finish::{self, Com, Hidden, to_base};
    let book = views_book(groups, points)?;
    let (mut coms, member, splits, masks_at) = views_coms(pcs, groups, Some(known), &book)?;
    let values = crate::zk::random_exts(member.layout.len() / 2);
    let tensor = Tensor::new(member.layout.clone(), to_base(&values))
        .map_err(|e| TabpfnError::Gkr(e.into()))?;
    let (c, d) = pcs
        .masked_commit(&[(&tensor, true)], Role::Fresh, None)
        .map_err(gkr_pcs)?;
    pcs.observe(&c, t);
    coms.push(Com {
        commitment: &c,
        members: vec![member],
        role: Role::Fresh,
        data: Some(&d),
    });
    let hidden = Hidden {
        com: coms.len() - 1,
        member: 0,
        messages: 0,
        splits,
        masks_at,
        pad_values: Some(&values[..masks_at]),
        mask_values: Some(&values[masks_at..]),
    };
    let end = finish::prove(pcs, &coms, &hidden, &book, t).map_err(TabpfnError::Statement)?;
    Ok(ViewsProof {
        values: Vec::new(),
        openings: Vec::new(),
        masked: Some((c.clone(), end)),
    })
}

/// The verifier of `prove_views_masked`.
fn verify_views_masked<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    points: &[Vec<EF>],
    proof: &ViewsProof<P::Commitment, P::Opening>,
    t: &mut crate::sumcheck::ProofTranscript,
) -> Result<()> {
    use crate::pcs::Role;
    use crate::zk::finish::{self, Com, Hidden};
    let Some((c, end)) = &proof.masked else {
        return Err(TabpfnError::Statement(
            "a plain views proof under masks".into(),
        ));
    };
    if !proof.values.is_empty() || !proof.openings.is_empty() {
        return Err(TabpfnError::Statement(
            "a masked views proof with the values of a plain one".into(),
        ));
    }
    let book = views_book(groups, points)?;
    let (mut coms, member, splits, masks_at) = views_coms(pcs, groups, None, &book)?;
    pcs.observe(c, t);
    coms.push(Com {
        commitment: c,
        members: vec![member],
        role: Role::Fresh,
        data: None,
    });
    let hidden = Hidden {
        com: coms.len() - 1,
        member: 0,
        messages: 0,
        splits,
        masks_at,
        pad_values: None,
        mask_values: None,
    };
    finish::verify(pcs, &coms, &hidden, &book, end, t)
        .map_err(|e| TabpfnError::Statement(format!("the views of com_W: {e}")))
}

/// Accept the views proof of the commitments `groups` of `com_W` under `digest`.
pub(crate) fn verify_views_of<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    digest: &[u8; 32],
    proof: &ViewsProof<P::Commitment, P::Opening>,
) -> Result<()> {
    let mut t = pcs.transcript(b"zktfm com_W views");
    let points = views_points(pcs, groups, digest, &mut t);
    if pcs.masked() {
        let in_parts: usize = groups[1..].iter().map(|g| g.members.len()).sum();
        if in_parts != groups[0].members.len() {
            return Err(TabpfnError::Statement(
                "the parts of com_W are not a partition of its whole".into(),
            ));
        }
        return verify_views_masked(pcs, groups, &points, proof, &mut t);
    }
    let whole = &groups[0].members;
    if proof.values.len() != whole.len() || proof.openings.len() != groups.len() {
        return Err(TabpfnError::Statement(
            "a views proof of another shape than com_W".into(),
        ));
    }
    // Every tensor of a part is a tensor of the whole, and every tensor of the whole
    // is in one part.
    let in_parts: usize = groups[1..].iter().map(|g| g.members.len()).sum();
    if in_parts != whole.len() {
        return Err(TabpfnError::Statement(
            "the parts of com_W are not a partition of its whole".into(),
        ));
    }
    t.observe_exts(&proof.values);
    for (g, opening) in groups.iter().zip(&proof.openings) {
        let claims = views_claims(g, whole, &points, &proof.values)?;
        let refs: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, c)| (*j, c)).collect();
        pcs.verify(&g.member_layouts(), &g.commitment, &refs, opening, &mut t)
            .map_err(|e| TabpfnError::Statement(format!("the views of com_W: {e}")))?;
    }
    Ok(())
}

/// The views proof of `com_W` as `commit_params` made it.
pub fn prove_views<P: Pcs<F, EF>>(
    pcs: &P,
    params: &Params,
    com_w: &Commitments<P>,
) -> Result<ViewsProof<P::Commitment, P::Opening>> {
    let groups = com_w.committed();
    let viewed: Vec<Committed<P::Commitment>> =
        com_w_views(params, &groups).into_iter().cloned().collect();
    let known = com_w_views(params, &com_w.groups);
    prove_views_on(pcs, &viewed, &known, &com_w.digest, &param_tensors(params)?)
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::pcs::{TrivialPcs, WhirPcs};

    /// A `com_W` of two views of different tensors, the parts of a made-up
    /// checkpoint with one weight changed: its views proof, made as honestly as the
    /// views allow, from either checkpoint, is refused; the honest one's is accepted.
    fn views_under<P: Pcs<F, EF>>(pcs: &P) {
        let mut tensors = BTreeMap::new();
        for (name, n) in [
            ("block0.a.w", 7usize),
            ("block0.a.b", 3),
            ("block1.c.w", 5),
            ("exp/e", 9),
        ] {
            let values: Vec<i64> = (0..3 * n as i64).map(|v| v * 7 - 11).collect();
            tensors.insert(
                name.to_string(),
                Tensor::<F>::from_int(&["x", "y"], &IntTensor::new(vec![n, 3], values)).unwrap(),
            );
        }
        let groups = com_w_groups(&tensors);
        let honest = Commitments::grouped(pcs, "test", &groups).unwrap();
        let mut changed = tensors.clone();
        changed.get_mut("block0.a.w").unwrap().evals_mut()[4] += F::from_u64(3);
        let other = com_w_groups(&changed);
        let mixed_groups: Vec<_> = std::iter::once(groups[0].clone())
            .chain(other[1..].iter().cloned())
            .collect();
        let mixed = Commitments::grouped(pcs, "test", &mixed_groups).unwrap();
        let verdict = |c: &Commitments<P>, t: &BTreeMap<String, Tensor<F>>| {
            let proof = prove_views_of(pcs, c, t)?;
            verify_views_of(pcs, &c.committed(), &c.digest, &proof)
        };
        verdict(&honest, &tensors).unwrap();
        assert!(verdict(&mixed, &tensors).is_err());
        assert!(verdict(&mixed, &changed).is_err());
        // The honest proof under another digest, i.e. of another statement.
        let proof = prove_views_of(pcs, &honest, &tensors).unwrap();
        assert!(verify_views_of(pcs, &honest.committed(), &[0; 32], &proof).is_err());
    }

    /// Two views which disagree under hidden weights: the whole and the tables of the
    /// toy's weights W1, the parts of W2, one weight of which is at `2^(w + 4)`, beyond
    /// its declared width, under one digest which binds them all, with the views proof
    /// and the setup proof made on that digest. The setup proof covers the whole only,
    /// which holds W1, and accepts; the views proof refuses, and only it does.
    #[test]
    fn mixed_views_under_hidden_weights() {
        let toy = crate::gkr::toy::Toy::new(crate::gkr::toy::ToyDims::small()).unwrap();
        let params = super::super::hidden::declare(&toy.params, 0);
        let mut changed = params.clone();
        let bits = params.hidden.as_ref().unwrap()["attn.k.w"];
        changed.layers.get_mut("attn.k").unwrap().weight.data[0] = 1 << (bits + 4);
        let pcs = TrivialPcs;
        let honest = com_w_groups_of(&params, &param_tensors(&params).unwrap());
        let other = com_w_groups_of(&params, &param_tensors(&changed).unwrap());
        let label = params_label(&params, &Pcs::<F, EF>::describe(&pcs));
        let known: Vec<Known<TrivialPcs>> = honest[..2]
            .iter()
            .chain(other[2..].iter())
            .enumerate()
            .map(|(i, g)| {
                let named: Vec<(&str, &Tensor<F>)> =
                    g.iter().map(|(n, t)| (n.as_str(), t)).collect();
                Known::commit_tagged(&pcs, &format!("{label}\ngroup {i}"), &named).unwrap()
            })
            .collect();
        let mixed = Commitments {
            whole: 2,
            ..Commitments::from_groups(&label, known).unwrap()
        };
        let describe = Pcs::<F, EF>::describe(&pcs);
        assert_eq!(
            com_w_digest(&describe, &params, &mixed.commitments()).unwrap(),
            mixed.digest
        );
        let views = prove_views(&pcs, &params, &mixed).unwrap();
        let widths = super::super::hidden::prove_widths(&pcs, &params, &mixed).unwrap();
        let groups = com_w_committed(&params, &mixed.commitments()).unwrap();
        super::super::hidden::verify_widths(&pcs, &params, &groups[0], &mixed.digest, &widths)
            .unwrap();
        let result = ComW::verified_hidden(
            &pcs,
            &super::super::hidden::without_weights(&params),
            mixed.commitments(),
            mixed.digest,
            &views,
            &widths,
        );
        assert!(
            matches!(&result, Err(TabpfnError::Statement(m)) if m.starts_with("the views of com_W")),
            "{result:?}"
        );
    }

    #[test]
    fn views_are_bound() {
        views_under(&TrivialPcs);
        views_under(&WhirPcs::default());
    }

    /// The forgery of the review of M7 at the size of the model: the whole of the
    /// exported checkpoint W and the parts of W', W with 64 weights of
    /// `block0.item.k` raised by 3, under one digest. Without the views proof, an
    /// offline proof under W' and a query under W verified against that digest; the
    /// trusted `com_W` of the verifier is now refused for it, under both commitments,
    /// and the honest `com_W` with its views proof is accepted.
    #[test]
    #[ignore]
    fn mixed_views_are_refused() {
        let dir = crate::model::export::export_dir_v2();
        let path = dir.join("params.safetensors");
        if !path.exists() {
            eprintln!("skipping: no v2 export in {}", dir.display());
            return;
        }
        let params = Params::load(&path).unwrap();
        let mut changed = params.clone();
        for x in changed
            .layers
            .get_mut("block0.item.k")
            .unwrap()
            .weight
            .data
            .iter_mut()
            .take(64)
        {
            *x += 3;
        }
        fn under<P: Pcs<F, EF>>(pcs: &P, params: &Params, changed: &Params) {
            let tensors = param_tensors(params).unwrap();
            let groups = com_w_groups(&tensors);
            let other = com_w_groups(&param_tensors(changed).unwrap());
            let mixed: Vec<_> = std::iter::once(groups[0].clone())
                .chain(other[1..].iter().cloned())
                .collect();
            let label = params_label(params, &pcs.describe());
            let mixed = Commitments::grouped(pcs, &label, &mixed).unwrap();
            assert_eq!(
                com_w_digest(&pcs.describe(), params, &mixed.commitments()).unwrap(),
                mixed.digest
            );
            for t in [&tensors, &param_tensors(changed).unwrap()] {
                let proof = prove_views_of(pcs, &mixed, t).unwrap();
                let r = ComW::verified(pcs, params, mixed.commitments(), mixed.digest, &proof);
                assert!(r.is_err(), "{}", pcs.name());
            }
            let honest = commit_params(pcs, params).unwrap();
            let proof = prove_views(pcs, params, &honest).unwrap();
            ComW::verified(pcs, params, honest.commitments(), honest.digest, &proof).unwrap();
        }
        under(&TrivialPcs, &params, &changed);
        under(&WhirPcs::default(), &params, &changed);
    }
}
