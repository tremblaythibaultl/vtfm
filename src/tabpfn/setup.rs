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
//! model. A commitment depends on the padded values only, so that a graph may read a
//! committed tensor under other axis names. The digest of `com_W` binds the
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

use p3_keccak::Keccak256Hash;
use p3_symmetric::CryptographicHasher;

use super::{Result, TabpfnError};
use crate::gkr::Known;
use crate::logup::Table;
use crate::model::{IntTensor, Params};
use crate::pcs::Pcs;
use crate::poly::{EF, F, Layout, Tensor, log2_ceil};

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

fn digest(bytes: &[u8]) -> [u8; 32] {
    Keccak256Hash.hash_iter_slices([bytes])
}

/// The digest of commitments under a label: the label, then every name, layout and
/// commitment, each field prefixed by its length so that no two lists of fields
/// share an encoding.
pub fn digest_of<C: serde::Serialize>(
    label: &str,
    layouts: &BTreeMap<String, Layout>,
    commitments: &BTreeMap<String, C>,
) -> Result<[u8; 32]> {
    if layouts.len() != commitments.len() || layouts.keys().ne(commitments.keys()) {
        return Err(TabpfnError::Statement(
            "the commitments and their layouts name different tensors".into(),
        ));
    }
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    field(label.as_bytes());
    for ((name, layout), c) in layouts.iter().zip(commitments.values()) {
        field(name.as_bytes());
        field(layout.describe().as_bytes());
        field(&serde_json::to_vec(c).map_err(|e| TabpfnError::Statement(e.to_string()))?);
    }
    Ok(digest(&bytes))
}

/// Commitments made once, by name, with what the prover keeps to open them.
pub struct Commitments<P: Pcs<F, EF>> {
    pub known: Known<P>,
    pub layouts: BTreeMap<String, Layout>,
    /// The digest of the label, which for `com_W` holds the configuration and the
    /// metadata the graphs are built from, and of every name, layout and commitment.
    pub digest: [u8; 32],
}

impl<P: Pcs<F, EF>> Commitments<P> {
    fn new(pcs: &P, label: &str, tensors: BTreeMap<String, Tensor<F>>) -> Result<Self> {
        Self::of(pcs, label, &tensors)
    }

    /// The commitments to tensors under a label, the tensors kept by the caller.
    pub fn of(pcs: &P, label: &str, tensors: &BTreeMap<String, Tensor<F>>) -> Result<Self> {
        let mut known = BTreeMap::new();
        let mut layouts = BTreeMap::new();
        for (name, t) in tensors {
            let (c, d) = pcs.commit(t);
            layouts.insert(name.clone(), t.layout().clone());
            known.insert(name.clone(), (c, d));
        }
        let commitments = known.iter().map(|(n, (c, _))| (n.clone(), c)).collect();
        let digest = digest_of(label, &layouts, &commitments)?;
        Ok(Self {
            known,
            layouts,
            digest,
        })
    }

    /// The commitments alone, which a verifier is given.
    pub fn commitments(&self) -> BTreeMap<String, P::Commitment> {
        self.known
            .iter()
            .map(|(n, (c, _))| (n.clone(), c.clone()))
            .collect()
    }

    pub fn hex_digest(&self) -> String {
        self.digest.iter().map(|b| format!("{b:02x}")).collect()
    }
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
        out.push_str(&format!(
            "layer {site} {:?} shift={} weight_bits={} clamp={} out_frac={} bias={}\n",
            layer.weight.shape,
            layer.shift,
            layer.weight_bits,
            layer.clamp_bits,
            layer.out_frac_bits,
            layer.bias.is_some()
        ));
    }
    for (key, bits) in &params.clamp_bits {
        out.push_str(&format!("clamp {key}={bits}\n"));
    }
    out
}

fn params_label(params: &Params) -> String {
    format!(
        "com_W {} {}\n{}",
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

/// The digest of `com_W` from its commitments and the parameter file's metadata,
/// which a verifier compares with the digest it trusts.
pub fn com_w_digest<C: serde::Serialize>(
    params: &Params,
    commitments: &BTreeMap<String, C>,
) -> Result<[u8; 32]> {
    digest_of(&params_label(params), &com_w_layouts(params)?, commitments)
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

/// The digest of `com_KV`, which binds the sizes of the cache with its commitment.
pub fn com_kv_digest<C: serde::Serialize>(
    params: &Params,
    n: usize,
    columns: usize,
    commitment: &C,
) -> Result<[u8; 32]> {
    let layouts = [("cache".to_string(), cache_layout(params, n, columns)?)].into();
    digest_of(
        "com_KV",
        &layouts,
        &[("cache".to_string(), commitment)].into(),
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
    for table in [exp_table(params)?, gelu_table(params)?] {
        for (c, name) in table.shape().column_names().into_iter().enumerate() {
            out.insert(name, table.column_tensor(c));
        }
    }
    Ok(out)
}

/// `com_W`: every parameter and the value columns of the large tables.
pub fn commit_params<P: Pcs<F, EF>>(pcs: &P, params: &Params) -> Result<Commitments<P>> {
    let com_w = Commitments::new(pcs, &params_label(params), param_tensors(params)?)?;
    // What the verifier recomputes from the metadata alone.
    let layouts = com_w_layouts(params)?;
    if com_w.layouts != layouts {
        return Err(TabpfnError::Statement(
            "the tensors of com_W and the layouts of its metadata differ".into(),
        ));
    }
    Ok(com_w)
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
    Commitments::new(pcs, "com_KV", [("cache".to_string(), cache)].into())
}
